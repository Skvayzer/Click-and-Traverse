"""The whole-body CAT task over mjlab Simulation and batched Torch tensors.

The custom step order intentionally preserves CAT's pre-final-integration
derived data, per-substep collision latching, delayed fields, and reward clip.
This task is consumed by our learner, rather than mjlab's example G1 PPO task.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from . import task_math as tm
from .config import hand_curriculum_threshold
from .energy import EnergyMeter, SHAPE as ENERGY_SHAPE
from .observation_contract import ACTOR_SIZE, CRITIC_SIZE
from .navigation import route_context,swept_root_clearance,hand_contrast_context,contrast_reward_terms

HAND_BODY_REGIONS=("trunk","head","arm","hand")
# Feet-planted thresholds measured, not enforced, in standing episodes of runs without reactive_stationary.
SHADOW_STATIONARY=dict(feet_m=.05,air_steps=5,grace_steps=30,root_m=.2,push_recover_steps=25,settle_wait_steps=25)


def _get(config,path,default=None):
    value=config
    for key in path.split('.'):
        if isinstance(value,dict):value=value.get(key,default)
        else:value=getattr(value,key,default)
        if value is None:return default
    return value


def _selected_data(data,ids):
    return SimpleNamespace(xpos=data.xpos[ids],xmat=data.xmat[ids])


class CATTask:
    """Stateful batched task. reset/step have no policy-learning side effects.

    ``step`` returns terminal observations before autoreset separately from
    ``obs``. A goal does not reset physics; first arrival is counted once.
    """
    observation_size=ACTOR_SIZE
    privileged_observation_size=CRITIC_SIZE
    action_size=29

    def __init__(self,sim,bank,config,*,collision=None,num_envs=None,device=None,seed=0,analytic_objects=None):
        from cat_mjlab import constants as const
        from cat_ppo.furniture.control import JOINT_NAMES,mjlab_observation_contract
        from cat_ppo.furniture.grippers import hand_sphere
        sizes=(_get(config,'num_obs',self.observation_size),_get(config,'num_pri',self.privileged_observation_size))
        if sizes!=(self.observation_size,self.privileged_observation_size):
            raise ValueError('Task requires native actor 222 / critic 310; obsolete observation contracts are unsupported')
        config['disable_hand_contrast']=True
        self.sim,self.bank,self.config,self.collision=sim,bank,config,collision
        self.math=SimpleNamespace(**{name:getattr(tm,name) for name in (
            'quat_mul','quat_rotate','quat_conj','delay_body_pos','navi_rotation','world_to_navi','matrix_rpy',
            'motor_targets','pd_torques','compute_cmd_from_rtf','update_phase','observations',
            'upper_stability_terms','native_rewards','heading_probe_points','yaw_tracking',
            'facing_probe_points','clearance_gate','safe_velocity_target','hysteresis')})
        self.route_context=route_context
        self.swept_root_clearance=swept_root_clearance
        self.hand_contrast_context=hand_contrast_context
        self.contrast_reward_terms=contrast_reward_terms
        self.compiled=False
        self.data,self.model=sim.data,sim.model
        self.device=self.data.qpos.device if device is None else torch.device(device)
        self.num_envs=len(self.data.qpos) if num_envs is None else num_envs
        self.analytic_objects=analytic_objects
        self.reactive_objects=analytic_objects if hasattr(analytic_objects,'advance') else None
        if analytic_objects is not None:
            if analytic_objects.state['start'].shape[0]!=self.num_envs or analytic_objects.state['start'].device!=self.device:
                raise ValueError('Analytic objects must match task worlds and device')
            self.analytic_object_state=analytic_objects.state
        if self.num_envs!=len(self.data.qpos):raise ValueError('Simulation world count differs')
        self.dt=float(_get(config,'ctrl_dt',.02));self.sim_dt=float(_get(config,'sim_dt',.002))
        po=config.get('physics_override') or {}
        if po:self.sim_dt=float(po.get('timestep',.002))   # opt-in P0 calibration (docs/cos_eval_more_scenes.md)
        if abs(self.dt-.02)>1e-9 or (abs(self.sim_dt-.002)>1e-9 and not po):raise ValueError('Migration requires CAT 20ms/2ms timing')
        self.n_substeps=int(round(self.dt/self.sim_dt))
        if abs(self.n_substeps*self.sim_dt-self.dt)>1e-9:raise ValueError('control period must be a whole number of physics steps')
        if self.model.nq!=36 or self.model.nv!=35 or self.model.nu!=29:raise ValueError('Expected fixed-Dex3 G1 with 29 actuators')
        for index,name in enumerate(JOINT_NAMES):
            if self.model.actuator(name).id!=index or self.model.joint(name).qposadr[0]!=7+index:
                raise ValueError(f'CAT coordinate ordering changed: {name}')
        if collision is None and bank.has_contrast:raise ValueError('Contrastive passages require body collision checks')
        if collision is not None and bank.reset_pool is None:raise ValueError('Body collision checks need certified reset pool')
        if bank.reset_pool is not None and bank.reset_pool.shape[-1]!=self.model.nq:raise ValueError('Reset model coordinate mismatch')
        self.balance_settings=getattr(bank,'balance_settings',None)
        if self.balance_settings is not None:
            from .balance import reward_overrides
            self.balance_reward=reward_overrides(self.balance_settings,config.get('flat_balance_reward'))
        self.hand_contrast=bool(_get(config,'wholebody_hand_contrast',False))
        self.checkpoint_selection_roles=tuple(getattr(bank, 'manifest', {}).get(
            'hand_posture_upgrade', {}).get('selection_roles', (0,1,2,3)))
        if self.hand_contrast!=bank.has_contrast:raise ValueError('Contrastive metadata and task flag must agree')
        self.hand_protection=bool(_get(config,'wholebody_hand_protection',False))
        hand_curriculum_threshold(config, getattr(bank, 'manifest', None))
        self.stabilization=bool(_get(config,'wholebody_stabilization',False))
        self.sdf_rate=bool(config.get('sdf_rate_obs',False))
        from .observation_contract import observation_contract
        self.contract=observation_contract(self.sdf_rate,bool(config.get('tracker')),bool(config.get('cadence')),bool((config.get('tracker') or {}).get('fullpath')))
        # Speed-dependent cadence (config 'cadence'): the stride frequency follows the commanded speed instead of a fixed
        # 1.3-1.5 Hz per episode (measured: 2.6-3.0 steps/s and 6.5-9 cm steps when told 0.15 m/s), and the policy
        # observes it. Ramped in from the old per-episode frequency over `ramp_steps` control steps.
        self.cadence=config.get('cadence');self._cadence_steps=0
        self.observation_size=len(self.contract['actor_features'])
        self.privileged_observation_size=len(self.contract['critic_features'])
        elbow_block=[n for n in self.contract['actor_features'] if n.startswith('pf.elbows.') and '.dfrate.' not in n]
        self.elbow_df_index=torch.tensor([i for i,n in enumerate(elbow_block) if n.startswith('pf.elbows.df.')],device=self.device)
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        self.all_ids=torch.arange(self.num_envs,device=self.device)
        tensor=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=self.device)
        self.init_q=tensor(const.DEFAULT_QPOS);self.nominal=self.init_q[7:]
        self.tracker=None;self.track_info=None
        if config.get('tracker'):
            from .tracking import ReferenceTracker,SOURCES
            tc=config['tracker']
            self.tracker=ReferenceTracker(self.num_envs,self.device,mix=[tuple(m) for m in tc['mix']],nominal_upper=self.nominal[12:],
                                          hold_plan=float(tc.get('hold_plan',0.)),commit=bool(tc.get('commit',False)),fallback=tc.get('fallback'),
                                          continuity=tc.get('continuity'),stall_plan=tc.get('stall_plan'),
                                          generator=self.generator)
            self.track_sigma=float(tc.get('sigma',.15));self.track_field=SOURCES.index('field')
            # COMBO4: in plan worlds the command says go whenever the route does, at the route (operator) speed, so a
            # hesitant plan can neither stop the gait nor switch off the stall cost (which follows the command)
            self.track_route_go=bool(tc.get('route_go',False))
            # Planner with a field reflex: planner v1 in the loop for the 'plan' source (cat_mjlab/planner/online.py),
            # and the reflex rule on the tracking terms (an arm whose hand is inside the band stops being tracked; the
            # pelvis error gets a deadband near obstacles). The potential-field and contact terms are untouched.
            self.online_planner=None;self.reflex=tc.get('reflex')
            pc=tc.get('planner')
            if pc:
                import mujoco
                from .model import assemble_training_xml
                from .planner.online import OnlinePlanner
                self.online_planner=OnlinePlanner(pc['path'],mujoco.MjModel.from_xml_string(assemble_training_xml()),self.device,
                    samples=pc.get('samples',4),steps=pc.get('steps',6),guidance=pc.get('guidance',2.),horizon=pc.get('horizon',2.),
                    interval=pc.get('interval',(.3,1.)),clear_cap=pc.get('clear_cap',.10),side_penalty=pc.get('side_penalty',.02),
                    switch_penalty=pc.get('switch_penalty',.1),seed=seed+17, clearance_margins=pc.get('clearance_margins'),
                    select=pc.get('select','clear'),safe_m=pc.get('safe_m',.05),arbitrate=pc.get('arbitrate'))
                # value_fn(privileged_state) -> V: set by an evaluation script for value-guided selection/arbitration
                self.value_fn=None;self.value_diag=dict(replans=0.,switched=0.,rejected=0.,spread=0.,gain=0.)
                self._critic_ref=self.contract['critic_features'].index('critic.ref.valid')
                self.plan_clear=torch.zeros(self.num_envs,device=self.device);self.plan_side=torch.zeros_like(self.plan_clear)
                self.plan_fresh=torch.zeros_like(self.plan_clear);self.plan_cont=torch.zeros_like(self.plan_clear)
            # Tracker v2 (S3, docs/fullpath_plan.md): full start->goal plans from a precomputed oracle bank fed through the
            # plan source, an extended reference block, foot tracking near hurdles, plan-relative clearance costs and a
            # deviation-triggered reflex. Plan worlds without a full plan act without a reference.
            self.fullpath=tc.get('fullpath');self.fullpath_feed=None
        # Home pose for the upper-body posture cost only (observations and the action
        # nominal are untouched, so the warm start is unaffected). The default hangs the
        # hands 3 cm from the thigh capsules; shoulder pitch -0.3 puts them 24 cm in
        # front of the hips with 13 cm of thigh clearance (FK-checked).
        self.upper_home=self.nominal[12:].clone()
        home_pitch=config.get('upper_home_shoulder_pitch')
        if home_pitch is not None:
            self.upper_home[3]=float(home_pitch);self.upper_home[10]=float(home_pitch)
        self.kps,self.kds,self.torque_limit=map(tensor,(const.KPs,const.KDs,const.TORQUE_LIMIT))
        self.energy_meter=EnergyMeter(self.num_envs,self.torque_limit,config.get('energy_config',{}))
        from .upper_control import action_scales, UpperGravity
        self.upper_action_scales=tensor(action_scales(config))
        from .lateral_corridor import ArmGeometry
        self.corridor_arms = ArmGeometry(self.model,self.device) if self.hand_contrast else None
        self.upper_gravity=UpperGravity(self.model,self.device) if config.get('upper_gravity_compensation',False) else None
        limits=tensor(self.model.jnt_range[1:]);center=limits.mean(-1);span=limits[:,1]-limits[:,0]
        factor=float(_get(config,'soft_joint_pos_limit_factor',.95))
        self.lower,self.upper=center-.5*span*factor,center+.5*span*factor
        self.site_names=['head','imu_in_pelvis','imu_in_torso',*const.FEET_SITES,*const.HAND_SITES,
                         *const.KNEE_SITES,*const.SHOULDER_SITES]
        self.site_ids=torch.tensor([self.model.site(n).id for n in self.site_names],device=self.device)
        self.elbow_ids=torch.tensor([self.model.site(n).id for n in ('left_elbow_probe','right_elbow_probe')],device=self.device)
        if getattr(self,'fullpath',None):
            import glob as _glob
            from .fullpath_tracker import FullPathBank,FullPathFeed
            fp=self.fullpath;files=sorted(f for pat in fp['plans'] for f in _glob.glob(pat))
            index={sc['scene_id']:i for i,sc in enumerate(self.bank.manifest['scenes'])}
            self.fullpath_bank=FullPathBank(files,self.model,self.bank,index,self.device,site_names=self.site_names,
                                            max_len=fp.get('max_len'))
            self.fullpath_feed=FullPathFeed(self.fullpath_bank,self.num_envs,self.device,lead=float(fp.get('lead',0.)))
            self.fullpath_share=float(fp.get('share',1.))
            print(f"full-path plans: {self.fullpath_bank.P} plans in {len(set(self.fullpath_bank.scene.tolist()))} scenes",flush=True)
        self.pelvis_site,self.torso_site=self.model.site('imu_in_pelvis').id,self.model.site('imu_in_torso').id
        self.pelvis_body=self.model.body('pelvis').id
        # Leg capsules for hand self-clearance: thigh hip->knee (MJCF thigh capsule r=.06),
        # shin knee->ankle (MJCF shin capsule r=.08). Hands are the .103 m envelopes.
        body=lambda n:self.model.body(n).id
        self.capsule_a_ids=torch.tensor([body('left_hip_pitch_link'),body('left_knee_link'),body('right_hip_pitch_link'),body('right_knee_link')],device=self.device)
        self.capsule_b_ids=torch.tensor([body('left_knee_link'),body('left_ankle_pitch_link'),body('right_knee_link'),body('right_ankle_pitch_link')],device=self.device)
        self.capsule_radii=torch.tensor([.06,.08,.06,.08],device=self.device)
        # Where each standing (reactive) episode started; leaving it is not avoidance.
        self.reactive_spot=torch.zeros((self.num_envs,2),device=self.device)
        # Stationary reactive standing (opt-in, config reactive_stationary): after a settle period both feet stay on
        # the floor (at most air_steps off) and neither foot moves more than feet_m from where it settled (no stepping,
        # no shuffling or sliding away); the pelvis keeps a loose root_m limit, so leaning and crouching stay allowed.
        # Violation ends the episode as a failure: protecting the hands must come from the upper body.
        self.reactive_stationary=self.config.get('reactive_stationary')
        self.reactive_air=torch.zeros((self.num_envs,2),dtype=torch.long,device=self.device)
        self.reactive_feet_spot=torch.zeros((self.num_envs,2,2),device=self.device)
        # Earliest step at which the spots are (re-)taken: grace_steps after reset, push_recover_steps after a push.
        # They are taken once the robot has been calm for 10 steps (pelvis < 0.15 m/s, both feet down), at most
        # settle_wait_steps later; the rule applies after.
        self.reactive_settle_at=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self.reactive_settled=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        if self.reactive_objects is not None and self.config.get('reactive_retreat_success_m') is not None:
            self.reactive_objects.retreat_success_m=float(self.config['reactive_retreat_success_m'])
        # Table-edge passages (generator: raise the hands past a 70-72 cm tabletop) for the table_* terms.
        self.table_scene=torch.tensor([(s.get('source') or {}).get('kind')=='table-edge-passage' for s in self.bank.manifest['scenes']],
                                      dtype=torch.bool,device=self.device)
        # Room passages that also get the anti-refusal terms (config passage_progress: hand-contrast passages and width
        # scaffolds, start -> goal along +x within 6 deg). Without them, stopping in front of a narrow cabinet passage
        # cost nothing in a room world, and after the table stages the policy stopped there instead of turning sideways.
        kinds=set(self.config.get('progress_passage_kinds') or ())
        self.passage_scene=torch.tensor([(s.get('source') or {}).get('kind') in kinds for s in self.bank.manifest['scenes']],
                                        dtype=torch.bool,device=self.device)
        self.refusal_training = self.config.get('refusal_training')
        if self.refusal_training:
            from .refusal_training import PASSAGE_KINDS
            self.refusal_passages = torch.tensor(
                [record.get('source', {}).get('kind') in PASSAGE_KINDS for record in self.bank.manifest['scenes']],
                dtype=torch.bool, device=self.device)
            event_cost = float(_get(self.config, 'wholebody.body_collision.event_penalty', 1.))
            soft_cost = float(self.config.get('contact_penalty') or self.config.get('passage_soft_contact') or 0.)
            self.refusal_timeout_cost = max(1., event_cost + soft_cost)
        # Room passages whose hand / elbow margins shrink with the room like CAT side gaps (hand_clearance_tight.passages):
        # between full-height cabinets the certified best hand clearance is ~11 cm, so the rooms' 9 cm / 20 cm margins
        # made every step inside a penalty the robot could not avoid, and stopping in front of the passage cost less.
        gate_kinds={'contrastive-hand-passage','width-curriculum-scaffold'} if self.config.get('passage_stall_gate') else set()
        self.stall_gate_scene=torch.tensor([(s.get('source') or {}).get('kind') in gate_kinds for s in self.bank.manifest['scenes']],
                                           dtype=torch.bool,device=self.device)
        soft_kinds={'contrastive-hand-passage','width-curriculum-scaffold'} if self.config.get('passage_soft_contact') is not None else set()
        self.soft_passage_scene=torch.tensor([(s.get('source') or {}).get('kind') in soft_kinds for s in self.bank.manifest['scenes']],
                                             dtype=torch.bool,device=self.device)
        tight_kinds={'contrastive-hand-passage','width-curriculum-scaffold'} if (self.config.get('hand_clearance_tight') or {}).get('passages') else set()
        self.tight_passage_scene=torch.tensor([(s.get('source') or {}).get('kind') in tight_kinds for s in self.bank.manifest['scenes']],
                                              dtype=torch.bool,device=self.device)
        # Protected table pairs: progress intervals of each pair along the certified route (module centre = half the
        # start-goal length + center_local_x_m, +-length_m / 2; the hand-contrast zones reach 0.6 m before / 0.4 m
        # after a pair) and the gap at tabletop height. NaN where a scene has no protected pair.
        spans=np.full((self.bank.count,3,2),np.nan,dtype=np.float32);gaps=np.full(self.bank.count,np.nan,dtype=np.float32)
        for k,record in enumerate(self.bank.manifest['scenes']):
            source=record.get('source') or {}
            if source.get('kind')!='table-edge-passage' or source['hand_contrast'].get('role')!='forward_protected':continue
            contrast=source['hand_contrast'];half=.5*float(np.linalg.norm(np.subtract(record['goal'][:2],record['start'][:2])))
            gaps[k]=float(contrast['table_gap_m'])
            for j,module in enumerate(contrast['modules'][:3]):
                centre=half+float(module['center_local_x_m']);spans[k,j]=(centre-.5*float(module['length_m']),centre+.5*float(module['length_m']))
        self.table_spans=torch.as_tensor(spans,device=self.device);self.table_gap=torch.as_tensor(gaps,device=self.device)
        self.reactive_calm=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self.leg_ids=torch.tensor([self.model.body(n).id for n in ('left_knee_link','left_ankle_roll_link','right_knee_link','right_ankle_roll_link')],device=self.device)
        self.hand_radii=tensor([hand_sphere(s)['radius'] for s in ('left','right')])
        sensor_names=[f'{prefix}_{frame}' for frame in ('pelvis','torso') for prefix in ('upvector','global_linvel','global_angvel','local_linvel','gyro')]
        sensor_names+=['left_foot_global_linvel','right_foot_global_linvel']
        self.sensor_indices={}
        for name in sensor_names:
            sensor=self.model.sensor(name);a=int(sensor.adr[0]);n=int(sensor.dim[0])
            self.sensor_indices[name]=slice(a,a+n)
        pairs=[('left_foot','floor'),('right_foot','floor'),('right_foot','left_foot'),('left_foot','right_shin'),('right_foot','left_shin')]
        # Hand sphere x leg capsule pairs (added by model.assemble_training_xml); columns 5:
        # feed the hand_self_contact flag. Guarded so older models without them still load.
        hand_pairs=[(f'furniture_{h}_hand_sphere',leg) for h in ('left','right') for leg in ('left_thigh','right_thigh','left_shin','right_shin')]
        try:
            for a,b in hand_pairs:self.model.geom(a);self.model.geom(b)
            pairs=pairs+hand_pairs
        except KeyError:
            pass
        self.hand_pair_count=len(pairs)-5
        # Opt-in hand vs torso/head/other arm/other hand pairs (model.hand_body_pairs), after the leg pairs.
        self.hand_body_start=len(pairs);self.hand_body_region=None
        if self.config.get('hand_body_contact'):
            from .model import hand_body_pairs
            extra=hand_body_pairs();pairs=pairs+[(a,b) for a,b,_ in extra]
            self.hand_body_region=torch.tensor([HAND_BODY_REGIONS.index(r) for _,_,r in extra],device=self.device)
        self.contact_pairs=torch.tensor([[self.model.geom(a).id,self.model.geom(b).id] for a,b in pairs],device=self.device)
        self.info={'energy_j':self.torque_limit.new_zeros((self.num_envs,*ENERGY_SHAPE)),
                   'energy_steps':torch.zeros(self.num_envs,dtype=torch.long,device=self.device)}
        self.navigation={};self.contrast={};self.episode={};self.telemetry={}
        self.obs={'state':torch.zeros((self.num_envs,self.observation_size),device=self.device),'privileged_state':torch.zeros((self.num_envs,self.privileged_observation_size),device=self.device)}
        self.scene_ids=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self.scene_episode_ema=torch.zeros(bank.count,device=self.device)
        self.scene_success_ema=torch.zeros_like(self.scene_episode_ema)
        self.curriculum_stage=torch.zeros((),dtype=torch.long,device=self.device)
        width=getattr(bank,'width_curriculum',None)
        self.curriculum_completed=torch.zeros(len(width['rung_widths_m']) if width else 3,dtype=torch.long,device=self.device)
        self.curriculum_goals=torch.zeros_like(self.curriculum_completed)
        self.probabilities=bank.probabilities(stage=self.curriculum_stage)
        self.navigation_counts=torch.zeros((4,2),dtype=torch.long,device=self.device)
        self.contrast_counts=torch.zeros((3,2),dtype=torch.long,device=self.device)
        # Public success counters describe the deployed SAPG leader. Sampling
        # continues to learn from the physical outcomes of every policy.
        self.policy_ids=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self.role_counts=torch.zeros((4,2),dtype=torch.long,device=self.device)
        self.zone_steps=torch.zeros((self.num_envs,6,3),dtype=torch.long,device=self.device)
        # Operator speed (slow-traversal fine-tune, docs/stationary_hands_20261113.md): the fields give the direction,
        # the operator the speed; per-episode cruise speed, a slower speed near obstacles, resets at rest in side gaps.
        self.operator_speed=config.get('operator_speed')
        if self.operator_speed:
            n_=self.num_envs;nominal_=float(self.operator_speed['nominal'])
            self.op_far=torch.full((n_,),nominal_,device=self.device);self.op_near=self.op_far.clone();self.op_speed=self.op_far.clone()
            self.op_use_near=torch.zeros(n_,dtype=torch.bool,device=self.device);self.op_timer=torch.zeros(n_,device=self.device)
            self.op_length_scale=torch.ones(n_,device=self.device);self.op_rest=torch.zeros(n_,dtype=torch.bool,device=self.device)
            self.anchor_free=torch.zeros(n_,dtype=torch.bool,device=self.device)
            self.op_speed_ema=self.op_far.clone()
            self.op_vel_ema=torch.zeros((n_,2),device=self.device)   # V3: mean pelvis velocity over smooth_tau
            self.op_over_ema=torch.zeros(n_,device=self.device)       # V5: share of the last ~2 s above the speed limit
            # V4: gaps and passages never pulled toward the anchor (E2 crosses them in a lunge at any command).
            gap_kinds={'side-gap','contrastive-hand-passage','width-curriculum-scaffold'} if self.operator_speed.get('gap_anchor_free') else set()
            self.op_gap_scene=torch.tensor([(s_.get('source') or {}).get('kind') in gap_kinds for s_ in self.bank.manifest['scenes']],
                                           dtype=torch.bool,device=self.device)
            if self.operator_speed.get('cat_anchor_free'):
                # V6: every goal-line (CAT) scene too: E2 sprints for the goal line in all of them.
                self.op_gap_scene|=self.bank.crossed_is_plane.to(self.device)
        if config.get('hand_speed_curriculum'):
            if config.get('hand_tolerance_curriculum'):
                raise ValueError('Run speed and tolerance curricula separately')
            from .speed_curriculum import initialize
            self.speed_state=initialize(config['hand_speed_curriculum'],self.num_envs,self.device)
        if config.get('hand_tolerance_curriculum'):
            from .tolerance_curriculum import initialize, RUNGS
            self.tolerance_state=initialize(config['hand_tolerance_curriculum'], self.device)
            self.tolerance_rungs=torch.tensor(RUNGS, device=self.device)
            self.tolerance_episode_rung=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
            self.tolerance_zone_steps=torch.zeros((self.num_envs,6),dtype=torch.long,device=self.device)
        self.outcome_counted=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.episode_reward=torch.zeros(self.num_envs,device=self.device)
        if getattr(self,'balance_settings',None) is not None:
            from .balance import posture_terms
            self.balance_terms=posture_terms
            centers=tensor(self.balance_settings['target_centers']);half=tensor(self.balance_settings['half_size'])
            self.balance_lower=centers-half;self.balance_upper=centers+half
            self.balance_streak=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self.raised_reset_fraction=float(_get(config,'hand_raised_reset_fraction',0.))
        if self.raised_reset_fraction > 0:
            from .raised_reset import build_raised_reset_pool
            pool,eligible,certificate=build_raised_reset_pool(self.model,bank.manifest,bank.path,
                _get(config,'wholebody.body_collision.bank_manifest'),proposal_path=collision.proposal_path,
                region_scale=float(_get(config,'hand_contrast_region_scale',.15)),
                tolerance=float(_get(config,'hand_contrast_metric_tolerance',.05)),
                upper_action_scale=action_scales(config) if config.get('upper_action_scales') else float(_get(config,'upper_action_scale',.8)))
            self.raised_reset_pool=tensor(pool)
            self.raised_reset_eligible=torch.as_tensor(eligible,device=self.device)
            config['hand_raised_reset_certificate']=certificate
        else:
            config.pop('hand_raised_reset_certificate',None)
        self._init_side_gap_curriculum()
        self._init_height_curriculum()
        self._init_sgs()
        self.robust=self.config.get('robustness');self._robust_steps=0
        # Upper-body motors (12-28) track the mean of the last two upper targets: removes the 25 Hz component of any
        # step-to-step dither exactly (the waist sawtooth on the real G1, 2026-10-21). Observations keep the policy's
        # own targets; the robot executor applies the same average.
        self.upper_average=bool(self.config.get('upper_target_average',False))
        self._dr_views={}
        if self.robust and (self.robust.get('friction') or self.robust.get('mass') or self.robust.get('com')):
            backend=getattr(self.sim,'backend',None)
            if backend is not None:     # MuJoCo Warp: per-world model fields (the CPU simulator has one world: skipped)
                self.torso_body=self.model.body('torso_link').id
                fields=tuple(f for f,k in (('pair_friction','friction'),('body_mass','mass'),('body_ipos','com')) if self.robust.get(k))
                backend.expand_model_fields(fields)
                self._dr_views={f:getattr(backend.model,f) for f in fields}
                self._dr_default={f:backend.get_default_field(f).clone() for f in fields}
        self.reset()
        # The released learner offsets EpisodeWrapper's horizon only. Native
        # task age remains zero for contact grace and held-odometry cadence.
        if bool(_get(config,'randomize_initial_episode_steps',True)):
            self.info['wrapper_steps']=torch.randint(int(_get(config,'episode_length',1000)),
                (self.num_envs,),generator=self.generator,device=self.device)
            if getattr(self,'balance_settings',None) is not None:
                self.info['wrapper_steps'][self.bank.flat_balance[self.scene_ids]]=0

    def set_policy_ids(self,policy_ids):
        """Assign fixed world policies; policy zero supplies success metrics.

        PPO and single-policy recordings default to all leader worlds. A
        runner must install SAPG assignments before collecting any outcomes;
        changing an already-observed population would mix metric definitions.
        """
        ids=torch.as_tensor(policy_ids,device=self.device)
        if (ids.shape!=(self.num_envs,) or ids.dtype==torch.bool or ids.is_complex()
                or ids.is_floating_point() or (ids<0).any()):
            raise ValueError('Expected one nonnegative integer policy ID per world')
        ids=ids.long()
        if not torch.equal(ids,self.policy_ids) and (self.navigation_counts!=0).any():
            raise ValueError('Cannot change policy assignment after recording outcomes')
        self.policy_ids=ids.clone()

    def enable_compilation(self,*,backend='inductor'):
        """Fuse pure task kernels without capturing mutable state or reset logic.

        No reduce-overhead/CUDA-graph pool is requested: fields and rollout
        storage already occupy substantial VRAM. Dynamic world batches let
        selective resets share kernels when Torch supports the operation.
        Compilation is lazy; the first control transitions perform compilation.
        """
        if self.compiled:return
        from .compilation import compile_batched_kernel
        for name,function in vars(self.math).items():
            setattr(self.math,name,compile_batched_kernel(function,backend=backend))
        for name in ('route_context','swept_root_clearance','hand_contrast_context','contrast_reward_terms'):
            setattr(self,name,compile_batched_kernel(getattr(self,name),backend=backend))
        self.energy_meter.sample=compile_batched_kernel(self.energy_meter.sample,backend=backend)
        if hasattr(self.bank,'enable_compilation'):self.bank.enable_compilation(backend=backend)
        if hasattr(self.collision,'enable_compilation'):self.collision.enable_compilation(backend=backend)
        if getattr(self,'balance_settings',None) is not None:self.balance_terms=compile_batched_kernel(self.balance_terms,backend=backend)
        self.compiled=True

    def _rand(self,shape,low=0.,high=1.):
        return low+(high-low)*torch.rand(shape,device=self.device,generator=self.generator)

    def _put(self,destination,key,ids,value):
        if key not in destination:
            destination[key]=torch.zeros((self.num_envs,*value.shape[1:]),device=value.device,dtype=value.dtype)
        destination[key][ids]=value

    def _sensor(self,name,ids):return self.data.sensordata[ids,self.sensor_indices[name]]

    def _poses(self,ids):return self.data.site_xpos[ids][:,self.site_ids]

    def _room_meta(self,ids):return {k:v[self.scene_ids[ids]] for k,v in self.bank.rooms.items()}

    def _navigation(self,ids,reset=False):
        root=self.data.qpos[ids,:2]
        meta=self._room_meta(ids)
        previous=root if reset else self.navigation['root_xy'][ids]
        segment=torch.zeros(len(ids),dtype=torch.long,device=self.device) if reset else self.navigation['segment'][ids]
        violation=torch.zeros(len(ids),dtype=torch.bool,device=self.device) if reset else self.navigation['violation'][ids]
        values=self.route_context(root,previous,segment,violation,meta['route'],meta['route_count'],
            meta['obstacles'],meta['obstacle_count'],radius=meta['navigation_radius'])
        values['enabled']=meta['enabled'];values['violation']&=meta['enabled']
        if self.config.get('route_recovery'):
            # Consecutive steps without a visible route point; drives the lost-route termination.
            previous_run=torch.zeros(len(ids),dtype=torch.long,device=self.device) if reset else self.navigation['blocked_run'][ids]
            values['blocked_run']=torch.where(values['blocked']&meta['enabled'],previous_run+1,torch.zeros_like(previous_run))
        for key in ('root_clearance','swept_clearance'):values[key]=torch.where(meta['enabled'],values[key],0.)
        for k,v in values.items():self._put(self.navigation,k,ids,v)
        metadata={k:v[self.scene_ids[ids]] for k,v in self.bank.contrast.items()}
        values=self.hand_contrast_context(metadata,values['progress_m'],values['tangent'],
            approach_distance=float(_get(self.config,'hand_contrast_approach_distance',0.)))
        for k,v in values.items():self._put(self.contrast,k,ids,v)

    def _init_side_gap_curriculum(self):
        """config 'side_gap_curriculum': per side-gap scene a width level (narrowest gap >= thresholds[k]) and its
        placement (gap centre xy, wall normal angle, wall half depth) for sideways starts; stage 0 samples only
        level 0 (widest) side gaps, advancing when >= advance of >= window resolved episodes at the current
        level are clean goals. Other scenes: level -1 (always sampled)."""
        sg=self.config.get('side_gap_curriculum')
        if not sg:
            self.side_levels=None;return
        import json as _json
        from cat_ppo.furniture.generalist_fields import scene_directory
        count=self.bank.count;levels=np.full(count,-1,dtype=np.int64);place=np.zeros((count,4),dtype=np.float32)
        widths=np.zeros(count,dtype=np.float32)
        for k,record in enumerate(self.bank.manifest['scenes']):
            info=(record.get('source') or {}).get('side_gap')
            if record.get('source',{}).get('kind')!='side-gap' or not info:
                continue
            width=min(info['gap_m'],info.get('gap2_m',9.));widths[k]=width
            levels[k]=next(l for l,t in enumerate(sg['thresholds']) if width>=t)
            spec=_json.loads((scene_directory(self.bank.manifest,self.bank.path,record)/'scene.json').read_text())
            a=[b for b in spec['boxes'] if b['name']=='w1_a'][0];b=[b for b in spec['boxes'] if b['name']=='w1_b'][0]
            place[k]=((a['center'][0]+b['center'][0])/2,(a['center'][1]+b['center'][1])/2,a['yaw'],a['half_size'][0])
        self.side_levels=torch.as_tensor(levels,device=self.device);self.side_place=torch.as_tensor(place,device=self.device)
        self.side_width=torch.as_tensor(widths,device=self.device)
        self.side_stage=0;self.side_counts=[0,0]
        self.side_placed=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.probabilities=self.bank.probabilities(self.bank.weights*(self.bank.weights>0)*((self.side_levels<0)|(self.side_levels<=0)),
                                                   stage=self.curriculum_stage)

    def _init_height_curriculum(self):
        """config 'height_curriculum' (scripts/generate_beam_bars.py scenes, source kind 'beam-bar'): per scene its
        difficulty level, 0 (a beam at 1.40 m, a 3 cm bar) to 7 (0.90 m, 0.19 m); stage s samples levels <= s and
        advances when >= advance of >= window resolved episodes at level s are clean goals (judged per block of window
        episodes). Other scenes: level -1, always sampled. The training simulator has no obstacle contact forces, so
        contact stays terminal here: the curriculum, not soft contact, makes the passes learnable."""
        hc=self.config.get('height_curriculum')
        if not hc:
            self.height_levels=None;return
        levels=[int(((r.get('source') or {}).get('beam_bar') or {}).get('level',-1))
                if (r.get('source') or {}).get('kind')=='beam-bar' else -1 for r in self.bank.manifest['scenes']]
        if max(levels)<0:raise ValueError('height_curriculum needs beam-bar scenes in the bank (scripts/generate_beam_bars.py)')
        self.height_levels=torch.as_tensor(levels,dtype=torch.long,device=self.device)
        self.height_stage=int(hc.get('start',0));self.height_counts=[0,0]
        self.probabilities=self.bank.probabilities(self.bank.weights*(self.bank.weights>0)*self._curriculum_mask(),
                                                   stage=self.curriculum_stage)

    def _curriculum_mask(self):
        """1 for scenes the side-gap and height curricula currently allow (levels <= their stages, or no level)."""
        mask=torch.ones(self.bank.count,device=self.device)
        if getattr(self,'side_levels',None) is not None:
            mask=mask*((self.side_levels<0)|(self.side_levels<=self.side_stage)).float()
        if getattr(self,'height_levels',None) is not None:
            mask=mask*((self.height_levels<0)|(self.height_levels<=self.height_stage)).float()
        return mask

    def _blocking(self):
        """Lazily built 2-D blocking footprint of every scene (cat_mjlab/blocking.py)."""
        if getattr(self,'_blocking_map',None) is None:
            from .blocking import BlockingMap
            self._blocking_map=BlockingMap(self.bank)
        return self._blocking_map

    def _blocking_probes(self,xy,heading,scenes,lookahead=.25):
        """Blocking distance/away-direction at body points AND ``lookahead`` m ahead along ``heading`` [n,2]
        (the ahead probes report distance + lookahead): the nearest blocking cell alone can be a side wall
        while a wall straight ahead is barely farther, and then nothing would stop the command. [n,2P],[n,2P,2]."""
        unit=heading/(torch.linalg.vector_norm(heading,dim=-1,keepdim=True)+1e-9)
        ahead=xy+lookahead*unit[:,None]
        blocking=self._blocking()
        d0,a0=blocking.sample(xy,scenes);d1,a1=blocking.sample(ahead,scenes)
        return torch.cat((d0,d1+lookahead),1),torch.cat((a0,a1),1)

    def _heading_command(self,ids,positions,root_xy,direction,velocity,active,teleop,store=False):
        """Gated heading error for command[:,3] (config 'heading_command').

        Reference heading psi_ref: the joystick's (integrated from its turn rate) in teleop worlds, the
        direction of travel in route worlds (CAT-style point navigation), the current facing when
        standing. Gate: would a body facing psi_ref fit here? Shoulder probes (+-0.16 m) and hand
        probes (+-0.22 m, minus the hand radius) beside the root and 0.3 m ahead along the travel
        direction; 0 at <= 5 cm clearance, 1 at >= 15 cm. Command = gate * wrap(psi_ref - facing): in
        the open the orientation is demanded (strafe, walk backward, turn in place); in a gap too
        narrow to face psi_ref it is not, and the policy may turn sideways to pass.
        """
        q=self.data.qpos[ids,3:7]
        facing_yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
        psi=torch.where(active,torch.atan2(direction[:,1],direction[:,0]),facing_yaw)
        reference=getattr(self,'psi_ref',None)
        if teleop is not None and reference is not None:
            psi=torch.where(teleop,reference[ids],psi)
        facing=torch.stack((psi.cos(),psi.sin()),-1)
        speed=torch.linalg.vector_norm(velocity,dim=-1)
        travel=torch.where((speed>.01)[:,None],velocity/speed.clamp_min(1e-6)[:,None],torch.zeros_like(velocity))
        scenes=self.scene_ids[ids]
        shoulders=self.math.facing_probe_points(root_xy,facing,travel,positions[:,9:11,2].mean(-1),half_width=.16)
        hands=self.math.facing_probe_points(root_xy,facing,travel,positions[:,5:7,2].mean(-1),half_width=.22)
        if self._commanded_blocking():
            # 2-D blocking footprint (cat_mjlab/blocking.py): a beam above the shoulders no longer reads as
            # "a body facing psi_ref does not fit", which released the heading and turned the robot sideways.
            blocking=self._blocking()
            clearance=torch.cat((blocking.sample(shoulders[...,:2],scenes)[0],blocking.sample(hands[...,:2],scenes)[0]-.10),-1)
        else:
            clearance=torch.cat((self.bank.sample('sdf',shoulders,scenes).reshape(len(ids),-1),
                                 self.bank.sample('sdf',hands,scenes).reshape(len(ids),-1)-.10),-1)
        gate=self.math.clearance_gate(clearance)
        error=torch.remainder(psi-facing_yaw+torch.pi,2*torch.pi)-torch.pi
        commanded=self._commanded(ids)
        if store:
            self._heading_gate,self._heading_error,self._heading_commanded=gate,error,commanded
        return torch.where(commanded,gate*error,torch.zeros_like(error))

    def _teleop_resample_body(self,due):
        """Joystick commands in the body frame: (forward, sideways, turn rate).

        Stop with p_stop; turn in place with p_turn (|rate| in [0.4, yaw_max]); THROUGH with p_through
        (p_through_cat in CAT scenes): forward along the scene's stored goal field at the root -- it routes
        under beams, over hurdles and through gaps -- with the reference heading turned to it, as an
        operator steers at an opening; toward the nearest obstacle with p_toward (translation only);
        otherwise forward in [vx_min, vx_max], sideways within +-vy_max and a turn rate within +-yaw_max.
        A stop also sets the reference heading to the current facing: stop means stand where you are.
        """
        t=self.config['teleop'];n=self.num_envs;i=self.info
        r=self._rand((n,));p_stop,p_turn=float(t['p_stop']),float(t['p_turn'])
        stop=r<p_stop;turn=(r>=p_stop)&(r<p_stop+p_turn)
        toward=~stop&~turn&(self._rand((n,))<float(t['p_toward']))
        vx=self._rand((n,),float(t['vx_min']),float(t['vx_max']));vy=self._rand((n,),-float(t['vy_max']),float(t['vy_max']))
        wz=self._rand((n,),-float(t['yaw_max']),float(t['yaw_max']))
        spin=self._rand((n,),.4,float(t['yaw_max']))*torch.where(self._rand((n,))<.5,-1.,1.)
        away=i['bf'][:,1,:2];norm=torch.linalg.vector_norm(away,dim=-1,keepdim=True)
        world=torch.where(norm>1e-6,-away/norm.clamp_min(1e-6),torch.zeros_like(away))
        toward=toward&(norm[:,0]>1e-6)          # no obstacle in range (open floor): keep the random command
        if t.get('mode')=='heading':            # commands are relative to the reference heading
            axis=torch.stack((self.psi_ref.cos(),self.psi_ref.sin()),-1)
            bx=(world*axis).sum(-1);by=(world*torch.stack((-axis[:,1],axis[:,0]),-1)).sum(-1)
        else:
            bx=(world*i['navi'][:,:2,0]).sum(-1);by=(world*i['navi'][:,:2,1]).sum(-1)
        speed=self._rand((n,),float(t['speed_min']),float(t['speed_max']))
        vx=torch.where(toward,speed*bx,vx);vy=torch.where(toward,speed*by,vy);wz=torch.where(toward,0.,wz)
        vx=torch.where(turn,0.,vx);vy=torch.where(turn,0.,vy);wz=torch.where(turn,spin,wz)
        if t.get('p_side'):
            # Pure sidesteps (side-gap curriculum): the gait a sideways passage needs, practised in the open.
            sidestep=~stop&~turn&~toward&(self._rand((n,))<float(t['p_side']))
            lateral=self._rand((n,),.15,.35)*torch.where(self._rand((n,))<.5,-1.,1.)
            vx=torch.where(sidestep,0.,vx);vy=torch.where(sidestep,lateral,vy);wz=torch.where(sidestep,0.,wz)
        q=self.data.qpos[:,3:7]
        facing=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
        if t.get('mode')=='heading':
            p_through=torch.where(self.bank.is_cat[self.scene_ids],float(t.get('p_through_cat',0.)),float(t.get('p_through',0.)))
            through=due&~stop&~turn&(self._rand((n,))<p_through)
            if bool(through.any()):
                goal=self.bank.sample('gf',self.data.qpos[:,None,:3],self.scene_ids)[:,0,:2]
                norm=torch.linalg.vector_norm(goal,dim=-1)
                through=through&(norm>1e-3)
                self.psi_ref=torch.where(through,torch.atan2(goal[:,1],goal[:,0]),self.psi_ref)
                fast=self._rand((n,),max(.2,float(t['vx_min'])),float(t['vx_max']))
                vx=torch.where(through,fast,vx);vy=torch.where(through,0.,vy);wz=torch.where(through,0.,wz)
            self.psi_ref=torch.where(due&stop,facing,self.psi_ref)
        command=torch.stack((vx,vy,wz),-1)*(~stop)[:,None]
        self.joystick_body=torch.where(due[:,None],command,self.joystick_body)
        self._teleop_timer=torch.where(due,self._rand((n,),float(t['hold_min']),float(t['hold_max'])),self._teleop_timer)

    def _joystick_body_to_world(self):
        """Body-frame (forward, sideways, turn rate) -> world-frame velocity + turn rate, every step."""
        body=self.joystick_body;navi=self.info['navi']
        if self.config.get('heading_command') and getattr(self,'psi_ref',None) is not None:
            # (forward, sideways) relative to the reference heading, which the turn rate rotates; the
            # walking direction stays fixed in the world while the body turns sideways in a gap.
            mask=getattr(self,'joystick_mask',None)
            spin=body[:,2]*self.dt if mask is None else torch.where(mask,body[:,2]*self.dt,torch.zeros_like(body[:,2]))
            self.psi_ref=torch.remainder(self.psi_ref+spin+torch.pi,2*torch.pi)-torch.pi
            axis=torch.stack((self.psi_ref.cos(),self.psi_ref.sin()),-1)
            world=body[:,:1]*axis+body[:,1:2]*torch.stack((-axis[:,1],axis[:,0]),-1)
        else:
            world=body[:,:1]*navi[:,:2,0]+body[:,1:2]*navi[:,:2,1]
        if getattr(self,'joystick',None) is None or self.joystick.shape!=world.shape:
            self.joystick=world.clone()
        else:
            mask=getattr(self,'joystick_mask',None)
            self.joystick=world if mask is None else torch.where(mask[:,None],world,self.joystick)
        self.joystick_yaw=body[:,2].clone()

    def _robust_scale(self):
        """Curriculum: robustness perturbations ramp linearly from 0 to full over `ramp_steps` control steps."""
        ramp=float(self.robust.get('ramp_steps',0))
        return 1. if ramp<=0 else min(1.,self._robust_steps/ramp)

    def _small_rotation(self,n,roll_pitch,yaw):
        """Quaternions (w,x,y,z) of random small rotations: roll/pitch ~ N(0, roll_pitch), yaw ~ N(0, yaw) [rad]."""
        angles=torch.randn((n,3),device=self.device,generator=self.generator)*torch.tensor([roll_pitch,roll_pitch,yaw],device=self.device)
        q=torch.zeros((n,4),device=self.device);q[:,0]=1.
        for axis in range(3):
            half=angles[:,axis]/2;r=torch.zeros((n,4),device=self.device);r[:,0]=half.cos();r[:,1+axis]=half.sin()
            q=self.math.quat_mul(q,r)
        return q

    def _pose_estimate(self,pose,ids):
        """What the robot's localisation reports for the pelvis (robustness training, actor inputs only): the true
        pose with this episode's constant mount error (rotation in the body frame + offset) and fresh jitter
        (xy / z position, yaw). Returns (estimated pose [n,7], world-frame error quaternion [n,4])."""
        r=self._robust_scale();n=len(ids);i=self.info
        noise=self.robust.get('pose_noise',[0.,0.,0.])
        q=self.math.quat_mul(pose[:,3:7],i['mount_quat'][ids])
        yaw=torch.randn(n,device=self.device,generator=self.generator)*float(noise[2])*r
        jitter=torch.zeros((n,4),device=self.device);jitter[:,0]=(yaw/2).cos();jitter[:,3]=(yaw/2).sin()
        q=self.math.quat_mul(jitter,q)
        p=pose[:,:3]+self.math.quat_rotate(pose[:,3:7],i['mount_offset'][ids])
        p=p+torch.randn((n,3),device=self.device,generator=self.generator)*torch.tensor([noise[0],noise[0],noise[1]],device=self.device)*r
        error=self.math.quat_mul(q,self.math.quat_conj(pose[:,3:7]))
        return torch.cat((p,q),-1),error

    def _init_sgs(self):
        """Success-Guided Sampling (Zhang et al., "A Balanced Data Diet", CoRL 2026, arXiv 2610.12465).

        A fixed set of task configurations is drawn before training: here every scene x `slots` fixed start
        states (base xy offset and yaw drawn once from the usual reset distribution; joint noise stays per
        episode). Per configuration the last H binary outcomes (clean goal: reached, nothing touched) are kept;
        at every reset the next configuration is drawn with
            w = (p+eps)^(kappa t) (1-p+eps)^(kappa(1-t)),  l = log(max(w,eps)+eps),  P ~ exp(l / max(T,1))
        which concentrates practice on the frontier (p near t) and away from mastered (p~1) and hopeless (p~0)
        configurations. Adaptations here (documented choices, not in the paper): the draw is WITHIN the fixed
        per-group experience masses (bank.sampling_masses: the skill groups keep their share), `uniform_mix`
        of each group is uniform (fine-tuning: mastered configurations keep a little practice), and a prior of
        `prior_count` pseudo-outcomes at the scene's measured success (per-scene evaluations) stands in for the
        empty buffers -- ~1500 episodes per update over ~14k configurations would take ~1000 updates to fill.
        Configurations never tried and without a prior get p = t (sampled first). Teleop episodes are not
        recorded (no goal). Scenes passed explicitly to reset() (evaluations, demos) keep the legacy random start.
        """
        sgs=self.config.get('sgs')
        if not sgs:
            self.sgs=None;return
        S=self.bank.count;K=int(sgs['slots']);H=int(sgs['history'])
        self.sgs=dict(K=K,H=H,t=float(sgs['target']),kappa=float(sgs['kappa']),T=float(sgs['temperature']),
                      eps=float(sgs['epsilon']),mix=float(sgs.get('uniform_mix',0.)))
        self.sgs_xy=self._rand((S,K,2),-1,1)
        self.sgs_yaw=self._rand((S,K),-np.pi/2,np.pi/2)
        self.sgs_hist=torch.zeros((S*K,H),dtype=torch.bool,device=self.device)
        self.sgs_count=torch.zeros(S*K,dtype=torch.long,device=self.device)
        self.sgs_ptr=torch.zeros(S*K,dtype=torch.long,device=self.device)
        prior_p=torch.full((S,),self.sgs['t'],device=self.device);prior_n=torch.zeros(S,device=self.device)
        index={s['scene_id']:i for i,s in enumerate(self.bank.manifest['scenes'])}
        for path in sgs.get('prior_files') or []:
            import json as _json
            from pathlib import Path as _Path
            for sid,row in _json.loads(_Path(path).read_text())['per_scene'].items():
                if sid in index:
                    prior_p[index[sid]]=float(row['clean']);prior_n[index[sid]]=float(sgs.get('prior_count',4.))
        self.sgs_prior_p=prior_p.repeat_interleave(K);self.sgs_prior_n=prior_n.repeat_interleave(K)
        self.sgs_env_config=torch.full((self.num_envs,),-1,dtype=torch.long,device=self.device)
        self.sgs_p=self._sgs_success()

    def _sgs_success(self):
        H=self.sgs['H']
        n=self.sgs_count.clamp_max(H).float();k=self.sgs_hist.float().sum(-1)
        denominator=n+self.sgs_prior_n
        return torch.where(denominator>0,(k+self.sgs_prior_n*self.sgs_prior_p)/denominator.clamp_min(1e-9),
                           torch.full_like(n,self.sgs['t']))

    def _sgs_probabilities(self):
        g=self.sgs;K=g['K'];eps=g['eps']
        p=self._sgs_success();self.sgs_p=p
        w=(p+eps)**(g['kappa']*g['t'])*(1-p+eps)**(g['kappa']*(1-g['t']))
        logits=torch.log(w.clamp_min(eps)+eps)/max(g['T'],1.)
        scene=torch.arange(len(p),device=self.device)//K
        valid=(self.bank.weights[scene]>0).float()
        q=torch.exp(logits-logits.max())*valid
        group=self.bank.sampling_ids[scene];G=len(self.bank.sampling_masses)
        total=torch.zeros(G,device=self.device).scatter_add_(0,group,q)
        members=torch.zeros(G,device=self.device).scatter_add_(0,group,valid)
        within=(1-g['mix'])*q/total[group].clamp_min(1e-30)+g['mix']*valid/members[group].clamp_min(1.)
        return self.bank.sampling_masses[group]*within

    def _sgs_record(self,done):
        """Write the outcome of every finished SGS episode into its configuration's ring buffer."""
        ended=done&(self.sgs_env_config>=0)
        teleop=getattr(self,'joystick_mask',None)
        if teleop is not None and self.config.get('teleop'):ended=ended&~teleop
        if not bool(ended.any()):return
        failure=torch.zeros_like(ended)
        for key in ('fall','obstacle','self_contact','numerical','body_collision','hand_violation','elbow_violation','outside_bounds','route_lost'):
            if key in self.episode:failure=failure|self.episode[key]
        clean=self.episode['goal_reached']&~failure
        ids=torch.nonzero(ended).flatten()
        cfg,order=self.sgs_env_config[ids].sort();outcome=clean[ids][order]
        first=torch.ones_like(cfg,dtype=torch.bool);first[1:]=cfg[1:]!=cfg[:-1]
        position=torch.arange(len(cfg),device=self.device)
        rank=position-torch.cummax(torch.where(first,position,torch.zeros_like(position)),0).values
        H=self.sgs['H']
        self.sgs_hist[cfg,(self.sgs_ptr[cfg]+rank)%H]=outcome
        self.sgs_ptr.index_add_(0,cfg,torch.ones_like(cfg));self.sgs_ptr%=H
        self.sgs_count.index_add_(0,cfg,torch.ones_like(cfg))

    def _commanded_blocking(self):
        """Blocking map for COMMANDED (room / keyboard) worlds. 'blocking_map_commanded' False keeps the rooms expert's
        command inputs (3-D field heading gate and guidance projection) while CAT-world rewards still use the map:
        a three-teacher student must show each teacher the inputs it was trained on."""
        own=self.config.get('blocking_map_commanded')
        return bool(self.config.get('blocking_map')) if own is None else bool(own)

    def _commanded(self,ids):
        """Worlds whose command is room-style (route or joystick velocity) rather than CAT's field command.

        Rooms always; with a joystick, also any other scene it drives (e.g. the flat scene for
        command-following tests) -- all worlds when no per-world mask exists (recorder / demo).
        """
        enabled=self.navigation['enabled'][ids]
        if getattr(self,'joystick',None) is None:return enabled
        mask=getattr(self,'joystick_mask',None)
        return enabled|(torch.ones_like(enabled) if mask is None else mask[ids])

    def _teleop_resample(self):
        """Joystick-style commands for teleoperated room episodes (config 'teleop').

        Every hold period a new command: a stop with probability p_stop, otherwise a speed in
        [speed_min, speed_max] toward the nearest obstacle (minus the root's distance-field gradient)
        with probability p_toward, else in a uniformly random direction. Nothing steers the command
        away from obstacles: contact ends the episode, so refusing a colliding command is learned.
        """
        t=self.config['teleop'];n=self.num_envs
        self._teleop_timer-=self.dt
        due=self.joystick_mask&(self._teleop_timer<=0)
        if not bool(due.any()):return
        if t.get('mode') in ('body','heading'):
            self._teleop_resample_body(due);return
        angle=self._rand((n,),-torch.pi,torch.pi);random_dir=torch.stack((angle.cos(),angle.sin()),-1)
        away=self.info['bf'][:,1,:2];norm=torch.linalg.vector_norm(away,dim=-1,keepdim=True)
        toward=torch.where(norm>1e-6,-away/norm.clamp_min(1e-6),random_dir)
        direction=torch.where((self._rand((n,))<float(t['p_toward']))[:,None],toward,random_dir)
        speed=self._rand((n,),float(t['speed_min']),float(t['speed_max']))*(self._rand((n,))>=float(t['p_stop']))
        self.joystick=torch.where(due[:,None],direction*speed[:,None],self.joystick)
        self._teleop_timer=torch.where(due,self._rand((n,),float(t['hold_min']),float(t['hold_max'])),self._teleop_timer)

    def _gate_head_pull(self,replacement,sdf):
        """Rooms: keep the head field's vertical component only with geometry near the head.

        Room fields were generated toward a goal at z=0.75 m, so within ~1.2 m of every goal the
        head-height field points steeply down (z -0.4..-0.9) with nothing overhead. That opened the
        crouch gate (posture rewards off) and headgf paid for diving the head toward the goal:
        measured torso pitch >15 deg in 54-60% of frames within 1 m of the goal, 0% beyond 2 m.
        """
        near=self.config.get('head_guidance_near_sdf')
        if near:
            replacement[:,0,2]=torch.where(sdf[:,0,0]<float(near),replacement[:,0,2],torch.zeros_like(replacement[:,0,2]))
        return replacement

    def _op_sample(self,n):
        op=self.operator_speed;lo,hi=float(op['min']),float(op['max'])
        if lo==hi:return torch.full((n,),lo,device=self.device)
        return torch.exp(np.log(lo)+self._rand((n,))*(np.log(hi)-np.log(lo)))

    def _operator_speed_step(self):
        """Current operator speed: the cruise speed, or the episode's slower speed while any body point is within near_sdf
        of an obstacle (approach fast, slow down at the gap); the cruise speed is re-drawn now and then."""
        op=self.operator_speed;nominal=float(op['nominal'])
        if op.get('resample'):
            lo,hi,p=(float(x) for x in op['resample'])
            self.op_timer-=self.dt;due=self.op_timer<=0
            if bool(due.any()):
                change=due&(self._rand((self.num_envs,))<p)
                self.op_far=torch.where(change,self._op_sample(self.num_envs),self.op_far)
                self.op_near=torch.minimum(self.op_near,self.op_far)
                self.op_length_scale=torch.maximum(self.op_length_scale,(nominal/self.op_far).clamp(1.,float(op['length_scale_max'])))
                self.op_timer=torch.where(due,self._rand((self.num_envs,),lo,hi),self.op_timer)
        near=self.info['sdf'][:,:11,0].amin(-1)<float(op['near_sdf'])
        self.op_speed=torch.where(self.op_use_near&near,self.op_near,self.op_far)
        self.op_speed_ema=.98*self.op_speed_ema+.02*self.op_speed      # ~1 s: the overspeed allowance while slowing down
        self.anchor_free=(torch.where(self.op_use_near,self.op_near,self.op_far)<float(op['anchor_free_below']))|self.op_gap_scene[self.scene_ids]

    def _operator_command(self,gf,bf,ids):
        """compute_cmd_from_rtf's direction (root guidance, projected so no limb moves into its obstacle) at the operator's
        speed. Stops only where that projection (nominal scale) leaves less than `cutout` m/s, instead of 0.2 m/s."""
        rtf,cgf,cbf=gf[:,1],gf[:,[0,3,4,5,6]],bf[:,[0,3,4,5,6]]
        v=rtf[:,:2]*.7
        bhat=cbf[:,:,:2]/(torch.linalg.vector_norm(cbf[:,:,:2],dim=-1,keepdim=True)+1e-9)
        limits=(bhat*cgf[:,:,:2]).sum(-1);projected=(bhat*v[:,None]).sum(-1)
        diff=(limits-projected)/(bhat.square().sum(-1)+1e-9)
        delta=torch.where((limits>projected)[:,:,None],diff[:,:,None]*bhat,0.)
        velocity=(v+delta.mean(1))*.75
        magnitude=torch.linalg.vector_norm(velocity,dim=-1)
        go=magnitude>=float(self.operator_speed['cutout'])
        ground=self.config.get('goal_ground')
        if ground:
            # Arrival stop, as the robot executor: command zero within `arrive` m of the goal, re-armed beyond `release`.
            if getattr(self,'op_arrived',None) is None:
                self.op_arrived=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
            distance=torch.linalg.vector_norm(self.data.qpos[ids,:2]-self.bank.goals[self.scene_ids[ids],:2],dim=-1)
            arrived=torch.where(self.op_arrived[ids],distance<float(ground['release']),distance<float(ground['arrive']))
            self.op_arrived[ids]=arrived
            go=go&~arrived
        direction=velocity/magnitude.clamp_min(1e-6)[:,None]
        speed=self.op_speed[ids]*go
        return torch.cat(((go.float()*.75)[:,None],direction*speed[:,None],torch.zeros_like(speed)[:,None]),-1)

    def _root_yaw(self,ids):
        q=self.data.qpos[ids,3:7];w,x,y,z=q.unbind(-1)
        return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

    def _track_dir(self,xy,ids):
        """Unit horizontal guidance at pelvis height (0.75 m) of each world's scene at xy [n, 2]; zero where it vanishes.
        Route worlds (rooms, cabinet passages) follow their route instead, as their navigation command does: their stored
        goal field leads elsewhere or stalls (traced in three failing rooms: the streamline settles 3-7 m from the start
        and oscillates in place), which left the field and plan references aiming at the wrong place."""
        pos=torch.cat((xy,torch.full_like(xy[:,:1],.75)),-1)[:,None]
        g=self.bank.sample('gf',pos,self.scene_ids[ids])[:,0,:2]
        m=torch.linalg.vector_norm(g,dim=-1,keepdim=True)
        d=torch.where(m>1e-3,g/m.clamp_min(1e-6),torch.zeros_like(g))
        meta=self._room_meta(ids);routed=meta['enabled']&(meta['route_count']>=2)
        if bool(routed.any()):
            from .navigation import route_direction
            d=torch.where(routed[:,None],route_direction(xy,meta['route'],meta['route_count']),d)
        return d

    @torch.no_grad()
    def _rank_plans(self,ids,xy,yaw,z,upper):
        """Tracker critic value of each candidate plan [m, K] and of acting with no reference [m] for env ids: the last
        privileged observation with its reference block rebuilt from the candidate (true root pose, as the critic sees it)."""
        t=self.tracker;m,k=xy.shape[:2]
        names=('plan_xy','plan_yaw','plan_z','plan_upper','plan_t','has_plan','mask_heading','mask_height','mask_upper')
        saved={n:getattr(t,n)[ids].clone() for n in names}
        base=self.obs['privileged_state'][ids]
        a=self._critic_ref;b=a+41
        root_xy=self.data.qpos[ids,:2];root_yaw=self._root_yaw(ids);navi=self.info['navi'][ids]
        obs=[]
        try:
            for j in range(k):
                t.plan_xy[ids],t.plan_yaw[ids],t.plan_z[ids],t.plan_upper[ids]=xy[:,j],yaw[:,j],z[:,j],upper[:,j]
                t.plan_t[ids]=0.;t.has_plan[ids]=True;t.mask_heading[ids]=1.;t.mask_height[ids]=1.;t.mask_upper[ids]=1.
                o=base.clone();o[:,a:b]=t.features(ids,root_xy,root_yaw,navi);obs.append(o)
        finally:
            for n,v in saved.items():getattr(t,n)[ids]=v
        none=base.clone();none[:,a:b]=0.
        v=self.value_fn(torch.cat(obs+[none],0)).float()
        return v[:m*k].reshape(k,m).T,v[m*k:]

    def _replan(self,ids,fresh_obs=True):
        """New planner chunks for the plan-source worlds among ids (cat_mjlab/planner/online.py): from the measured state,
        or with tracker continuity (COMBO4) from the executing plan's own state at the current plan time, toward a goal
        ahead of the plan's route progress, while the robot is within the re-anchor distance of the plan."""
        t=self.tracker
        if self.online_planner is None or len(ids)==0:return
        ids=ids[t.is_plan[ids]]
        if len(ids)==0:return
        feed=getattr(self,'fullpath_feed',None)
        if feed is not None:
            fpw=feed.plan[ids]>=0
            if bool(fpw.any()):
                fid=ids[fpw]
                xy,yaw,z,upper,roll,pitch,legs=feed.chunk(fid,t.route_speed[fid])
                t.set_plan(fid,xy,yaw,z,upper,torch.full((len(fid),),.1,device=self.device),roll=roll,pitch=pitch,legs=legs)
                t.has_full[fid]=False
                self.plan_clear[fid]=.1;self.plan_side[fid]=0.;self.plan_fresh[fid]=1.;self.plan_cont[fid]=0.
            ids=ids[~fpw]
            if len(ids)==0:return
        op=self.online_planner;d=self.data
        qpos,qvel=d.qpos[ids,:36],d.qvel[ids,:35]
        cont=t.continuing(ids,qpos[:,:2])
        goal_xy,goal_yaw=t.route_goal(ids,op.horizon)
        if bool(cont.any()):
            pq,pv=t.plan_state(ids)
            qpos=torch.where(cont[:,None],pq,qpos);qvel=torch.where(cont[:,None],pv,qvel)
            gxy,gyaw=t.route_goal(ids,op.horizon,from_xy=pq[:,:2])
            goal_xy=torch.where(cont[:,None],gxy,goal_xy);goal_yaw=torch.where(cont,gyaw,goal_yaw)
        prev_ok=t.has_plan[ids]
        ahead=[t.plan_at(ids,t.plan_t[ids]+.1*k) for k in range(1,11)]
        prev=torch.stack([a[0] for a in ahead],1);prev_yaw=torch.stack([a[1] for a in ahead],1)
        rank=self._rank_plans if (fresh_obs and getattr(self,'value_fn',None) is not None) else None
        xy,yaw,z,upper,interval,stats=op.plan(qpos,qvel,self.scene_ids[ids],self.bank,goal_xy,goal_yaw,
                                              t.route_speed[ids],t.still[ids],prev_xy=prev,prev_yaw=prev_yaw,prev_ok=prev_ok,
                                              rank=rank,rows=ids)
        if 'value_chosen' in stats:
            vd=self.value_diag;vd['replans']+=len(ids);vd['switched']+=float(stats['value_switched'].sum())
            vd['spread']+=float(stats['value_spread'].sum());vd['gain']+=float((stats['value_chosen']-stats['value_none']).sum())
            if 'margin_accepted' in stats:vd['rejected']+=float((~stats['margin_accepted']).sum())
            keep_=getattr(self,'value_samples',None)
            if keep_ is not None and sum(len(x) for x in keep_)<400000:
                keep_.append(torch.stack((stats['value_chosen']-stats['value_none'],stats['value_spread'],
                                          self.scene_ids[ids].float()),-1).cpu())
        t.set_plan(ids,xy,yaw,z,upper,interval,roll=stats.get('roll'),pitch=stats.get('pitch'),legs=stats.get('legs'))
        if 'margin_accepted' in stats:
            rejected = ids[~stats['margin_accepted']]
            t.has_plan[rejected] = False
            t.has_full[rejected] = False
            t.plan_retry[rejected] = .6
        self.plan_clear[ids]=stats['min_clear'];self.plan_side[ids]=stats['sideways'];self.plan_fresh[ids]=1.
        self.plan_cont[ids]=cont.float()

    def _track_command(self,command,command_delay,root_xy,odom_xy):
        """While a reference is active the operator command points at the reference 0.3 s ahead, at its speed (the
        delayed command from the pose the actor observes). Same layout as _operator_command: (0.75 go, v_xy, 0)."""
        t=self.tracker;valid=t.valid
        if not bool(valid.any()):return command,command_delay
        target,_=t.targets(self.all_ids,.3)
        if self.track_route_go:
            far,_=t.targets(self.all_ids,1.)
            here,_,_,_=t.plan_at(self.all_ids,t.plan_t)
            route_dir=t._tangent(self.all_ids,t.s);route_dir=torch.stack((route_dir.cos(),route_dir.sin()),-1)
            plan_go=t.is_plan&t.has_plan&~t.still&(t.route_speed>.05)
        def make(xy):
            d=target-xy;dist=torch.linalg.vector_norm(d,dim=-1);go=(t.speed>.05)&(dist>.05)
            v=d/dist.clamp_min(1e-6)[:,None]*(t.speed*go)[:,None]
            if self.track_route_go:
                # aim at the 0.3 s point, or at the 1.0 s point once the 0.3 s point is reached or passed, or along the
                # route when the plan itself stands still; always at the route speed while the route says go
                passed=((target-here)*(xy-target)).sum(-1)>0
                aim=torch.where(((dist>.05)&~passed)[:,None],d,far-xy)
                n=torch.linalg.vector_norm(aim,dim=-1)
                aim=torch.where((n>.02)[:,None],aim/n.clamp_min(1e-6)[:,None],route_dir)
                go=torch.where(plan_go,torch.ones_like(go),go)
                v=torch.where(plan_go[:,None],aim*t.route_speed[:,None],v)
            return torch.cat(((go.float()*.75)[:,None],v,torch.zeros_like(dist)[:,None]),-1)
        m=valid[:,None]
        return torch.where(m,make(root_xy),command),torch.where(m,make(odom_xy),command_delay)

    def _fields(self,positions,root_xy,ids,store=False):
        scenes=self.scene_ids[ids]
        gf,bf,sdf=(self.bank.sample(k,positions,scenes) for k in ('gf','bf','sdf'))
        sdf=sdf.clone();sdf[:,5:7,0]-=self.hand_radii
        nav={k:v[ids] for k,v in self.navigation.items()};meta=self._room_meta(ids)
        delta=nav['target']-root_xy;length=torch.linalg.vector_norm(delta,dim=-1)
        direction=delta/length.clamp_min(1e-6)[:,None]
        visible=self.swept_root_clearance(root_xy,nav['target'],meta['obstacles'],meta['obstacle_count'],radius=meta['navigation_radius'])>0
        active=visible&~nav['blocked']&~nav['violation']
        speed=torch.linalg.vector_norm(nav['guidance'][:,:2],dim=-1)
        recovery=self.config.get('route_recovery')
        if recovery:
            # Lost the route (neither the carrot nor the route projection is in straight-line view):
            # the command used to drop to zero and the guidance to vanish, so the robot was told to
            # stand with no direction until the 80 s timeout. Follow the scene's stored geodesic
            # (FMM) goal field instead -- it routes around the obstacles -- until the route is visible.
            lost=nav['enabled']&nav['blocked']&~nav['violation']
            horizontal=gf[:,1,:2];magnitude=torch.linalg.vector_norm(horizontal,dim=-1)
            lost=lost&(magnitude>1e-3)
            direction=torch.where(lost[:,None],horizontal/magnitude.clamp_min(1e-6)[:,None],direction)
            speed=torch.where(lost,torch.full_like(speed,float(recovery['speed'])),speed)
            active=active|lost
        joystick=getattr(self,'joystick',None);teleop=None
        if joystick is not None:
            # Teleoperation (recordings / keyboard demo): a commanded world-frame velocity [N,2]
            # replaces the route. Everything downstream is unchanged: the root guidance is the raw
            # command, other body points get the usual obstacle-projected guidance, and the policy
            # sees the same fields -- nothing here steers the command away from obstacles.
            joy=joystick[ids];joy_speed=torch.linalg.vector_norm(joy,dim=-1)
            mask=getattr(self,'joystick_mask',None)
            teleop=torch.ones_like(joy_speed,dtype=torch.bool) if mask is None else mask[ids]
            direction=torch.where((teleop&(joy_speed>1e-3))[:,None],joy/joy_speed.clamp_min(1e-6)[:,None],direction)
            speed=torch.where(teleop,joy_speed,speed);active=torch.where(teleop,joy_speed>1e-3,active)
        if self.operator_speed:
            route=torch.ones_like(active) if teleop is None else ~teleop
            speed=torch.where(route,self.op_speed[ids],speed)
        if hasattr(self, 'speed_state'):
            from .speed_curriculum import speed_limit
            scoped, cap, hold=speed_limit(self.speed_state,{k:v[ids] for k,v in self.contrast.items()},ids,self.dt)
            speed=torch.where(scoped,torch.minimum(speed,cap),speed)
        velocity=direction*(speed*active)[:,None]
        yaw_command=torch.zeros_like(velocity[:,0])
        joystick_yaw=getattr(self,'joystick_yaw',None)
        if teleop is not None and joystick_yaw is not None:
            yaw_command=torch.where(teleop,joystick_yaw[ids],yaw_command)
        if self.config.get('heading_command'):
            yaw_command=self._heading_command(ids,positions,root_xy,direction,velocity,active,teleop,store=store)
        deadband=self.config.get('heading_deadband')
        if deadband is None:
            turning=yaw_command.abs()>.05
        else:
            # A standing robot never holds its heading to 0.05 rad, so that threshold kept the gait on (and the
            # robot marking time, drifting ~1.2 m in 20 s) with no command at all. Hysteresis: start turning in
            # place above `on`, keep turning until below `off`; a held turn key (joystick yaw rate) turns at once.
            on,off=(float(v) for v in deadband)
            if getattr(self,'_turning',None) is None:
                self._turning=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
            error=yaw_command.abs()
            turning=self.math.hysteresis(error,self._turning[ids],on=on,off=off)
            if teleop is not None and joystick_yaw is not None:
                turning=turning|(teleop&(joystick_yaw[ids].abs()>.05))
            if store:
                self._turning[ids]=turning
        moving=(torch.linalg.vector_norm(velocity,dim=-1)>.01)|turning   # turning in place moves the feet
        room_command=torch.cat((torch.where(moving,.75,0.)[:,None],velocity,yaw_command[:,None]),-1)
        replacement=gf.clone();replacement[:,:,:2]=direction[:,None]*.6
        replacement=self._gate_head_pull(replacement,sdf)
        if hasattr(self, 'speed_state'):
            replacement=torch.where(hold[:,None,None],0.,replacement)
        if self._commanded_blocking():
            # Remove the command's component into BLOCKING obstacles only (2-D footprint, 0.25-0.95 m). The 3-D
            # projection below cut the forward guidance of the feet at every hurdle (0.0 vs 0.8 field-driven)
            # and of head/shoulders at every beam, and feetgf/headgf paid for not advancing: keyboard practice in
            # CAT scenes taught refusing (v3, v4), which leaked into field mode. Vertical (step/duck) is kept.
            distance,away=self._blocking_probes(positions[...,:2],direction,scenes)
            P=positions.shape[1];replacement=replacement.clone();horizontal=replacement[...,:2]
            for half in (slice(0,P),slice(P,2*P)):      # at the point, then 0.25 m ahead of it
                inward=(horizontal*away[:,half]).sum(-1,keepdim=True).clamp_max(0)
                horizontal=horizontal-inward*away[:,half]*(distance[:,half]<.5)[...,None]
            replacement[...,:2]=horizontal
            replacement*=active[:,None,None]
        else:
            normal=bf/(torch.linalg.vector_norm(bf,dim=-1,keepdim=True)+1e-9)
            inward=(replacement*normal).sum(-1,keepdim=True).clamp_max(0)
            replacement-=inward*normal*(sdf<.5);replacement*=active[:,None,None]
        replacement[:,1]=torch.cat((velocity,torch.zeros_like(velocity[:,:1])),-1)
        commanded=self._commanded(ids)
        gf=torch.where(commanded[:,None,None],replacement,gf)
        cmd=self.math.compute_cmd_from_rtf(gf[:,1],gf[:,[0,3,4,5,6]],bf[:,[0,3,4,5,6]])
        if self.operator_speed:cmd=self._operator_command(gf,bf,ids)
        cmd=torch.where(commanded[:,None],room_command,cmd)
        if self.reactive_objects is not None:
            active=self.reactive_objects.state['active'][ids]
            # Standing episodes get a zero command; the walking variant keeps the route command.
            hold=active&~self.reactive_objects.state['walking'][ids]
            gf=torch.where(hold[:,None,None],0.,gf)
            bf=torch.where(active[:,None,None],0.,bf)
            sdf=torch.where(active[:,None,None],10.,sdf)
            cmd=torch.where(active[:,None],0.,cmd)
        if self.analytic_objects is not None:
            # Dynamic perception has zero added latency. Use actual body/world
            # geometry for both actor and critic, independent of held odometry
            # used by the legacy static field. Navigation commands stay static.
            radii=sdf.new_zeros((1,positions.shape[1],1));radii[:,5:7,0]=self.hand_radii
            gf,bf,sdf=self.analytic_objects.merge(self._poses(ids),ids,self.data.time[ids],
                gf,bf,sdf,radii)
        if self.reactive_objects is not None and bool(_get(self.config,'reactive_hand_guidance',False)):
            # gf is zeroed above before the object is merged, and merge computes
            # guidance = gf - inward*normal, which stays zero when gf is zero. That left
            # handsgf -- the only reward term anywhere that depends on hand VELOCITY
            # relative to an obstacle -- identically zero in exactly the scenes built to
            # train hand retreat. Point the hand guidance along the outward normal so
            # moving away from the object is what earns the alignment reward.
            active=self.reactive_objects.state['active'][ids]
            outward=bf[:,5:7]/(torch.linalg.vector_norm(bf[:,5:7],dim=-1,keepdim=True)+1e-6)
            gf=gf.clone();gf[:,5:7]=torch.where(active[:,None,None],outward,gf[:,5:7])
        return gf,bf,sdf,cmd

    def _elbow_fields(self,ids,actor):
        positions=self.data.site_xpos[ids][:,self.elbow_ids]
        if actor:positions=self.math.delay_body_pos(self.data.qpos[ids],self.info['odom_delay'][ids],positions)
        scenes=self.scene_ids[ids]
        gf,bf,sdf=(self.bank.sample(k,positions,scenes) for k in ('gf','bf','sdf'))
        sdf=sdf-.05
        command=self.info['command_delay' if actor else 'command'][ids]
        xy=.6*command[:,1:3]/torch.linalg.vector_norm(command[:,1:3],dim=-1,keepdim=True).clamp_min(1e-6)
        replacement=gf.clone();replacement[:,:,:2]=xy[:,None]
        normal=bf/(torch.linalg.vector_norm(bf,dim=-1,keepdim=True)+1e-9)
        replacement-=(replacement*normal).sum(-1,keepdim=True).clamp_max(0)*normal*(sdf<.5)
        replacement*=(command[:,0]>.5)[:,None,None]
        gf=torch.where(self.navigation['enabled'][ids,None,None],replacement,gf)
        if self.reactive_objects is not None:
            active=self.reactive_objects.state['active'][ids]
            gf=torch.where(active[:,None,None],0.,gf);bf=torch.where(active[:,None,None],0.,bf)
            sdf=torch.where(active[:,None,None],10.,sdf)
            gf,bf,sdf=self.reactive_objects.arm_fields(self.data,ids,gf,bf,sdf)
        elif self.analytic_objects is not None:
            gf,bf,sdf=self.analytic_objects.merge(self.data.site_xpos[ids][:,self.elbow_ids],ids,
                self.data.time[ids],gf,bf,sdf,.05)
        move=(self.info['step'][ids]==0)|(self.info['command'][ids,0]>.5)
        gf=gf*move[:,None,None]/(torch.linalg.vector_norm(gf,dim=-1,keepdim=True)+1e-6)
        bf=bf/(torch.linalg.vector_norm(bf,dim=-1,keepdim=True)+1e-6)
        if actor:
            navi=self.info['navi_actor' if getattr(self,'robust',None) else 'navi'][ids]
            gf=self.math.world_to_navi(navi,gf)
            bf=self.math.world_to_navi(navi,bf)*(sdf<.5);sdf=sdf.clamp(-1,.5)
        return torch.cat((gf.flatten(1),bf.flatten(1),sdf.flatten(1)),-1)

    def _observe(self,ids,contacts):
        info={k:v[ids] for k,v in self.info.items()}
        elbow_true=self._elbow_fields(ids,False);elbow_actor=self._elbow_fields(ids,True)
        self._put(self.info,'elbow_clearance',ids,elbow_true[:,-2:])
        level=float(_get(self.config,'noise_config.level',1.))
        noise={key:self._rand((len(ids),size),-1,1)*level*float(_get(self.config,'noise_config.scales.'+key,scale))
               for key,size,scale in (('gyro',3,.2),('gravity',3,.05),('joint_pos',29,.03),('joint_vel',29,1.5))}
        site_rotation=self.data.site_xmat.reshape(self.num_envs,-1,3,3)[ids,self.pelvis_site]
        gravity=-site_rotation[:,2,:]
        sdf_rate=None
        if self.sdf_rate:
            # Rate of change of what the actor already sees (delayed hand distances, elbow distances).
            current=torch.cat((info['sdf_delay'][:,5:7].reshape(len(ids),2),torch.nan_to_num(elbow_actor)[:,self.elbow_df_index]),-1)
            if 'sdf_rate_prev' not in self.info:self.info['sdf_rate_prev']=torch.zeros((self.num_envs,4),device=self.device)
            fresh=(info['step']==0)[:,None]
            sdf_rate=torch.where(fresh,0.,(current-self.info['sdf_rate_prev'][ids])/self.dt).clamp(-3.,3.)
            self.info['sdf_rate_prev'][ids]=current
        if self.config.get('eval_hide_actor_fields'):
            info['gf_delay'] = torch.zeros_like(info['gf_delay'])
            info['bf_delay'] = torch.zeros_like(info['bf_delay'])
            info['sdf_delay'] = torch.full_like(info['sdf_delay'], .5)
            elbow_actor = torch.zeros_like(elbow_actor)
            elbow_actor[:, -2:] = .5
            if sdf_rate is not None:
                sdf_rate = torch.zeros_like(sdf_rate)
        result=self.math.observations(keep_yaw=bool(self.config.get('yaw_command') or self.config.get('heading_command')),sdf_rate=sdf_rate,joint_pos=self.data.qpos[ids,7:],joint_vel=self.data.qvel[ids,6:],nominal=self.nominal,
            gyro=self._sensor('gyro_pelvis',ids),gravity=gravity,linear_velocity=self._sensor('local_linvel_pelvis',ids),
            noise=noise,last_action=info['last_act'],targets=info['motor_targets'],command=info['command'],
            command_delay=info['command_delay'],foot_height=info['foot_height'],phase=info['phase'],
            navi=info['navi_actor'] if getattr(self,'robust',None) else info['navi'],
            gf=info['gf'],bf=info['bf'],sdf=info['sdf'],gf_delay=info['gf_delay'],bf_delay=info['bf_delay'],sdf_delay=info['sdf_delay'],
            positions=info['positions'],velocities=info['velocities'],torso_rpy=info['torso_rpy'],gait=info['gait'],contacts=contacts,
            kp=info['kp'],kd=info['kd'],rfi=info['rfi'],elbow_true=elbow_true,elbow_actor=torch.nan_to_num(elbow_actor))
        if self.tracker is not None:
            # Reference block: the actor's from the pose it observes (held estimate, its heading frame), the critic's
            # from the true pose.
            navi_a=info['navi_actor'] if getattr(self,'robust',None) else info['navi']
            est=info['odom_delay'][:,:2] if 'odom_delay' in info else self.data.qpos[ids,:2]
            fa=self.tracker.features(ids,est,torch.atan2(navi_a[:,1,0],navi_a[:,0,0]),navi_a)
            ft=self.tracker.features(ids,self.data.qpos[ids,:2],self._root_yaw(ids),info['navi'])
            result=dict(result,state=torch.cat((result['state'],fa),-1),privileged_state=torch.cat((result['privileged_state'],ft),-1))
        if self.cadence:
            hz=(info['phase_dt']/(2*torch.pi*self.dt))[:,None]
            result=dict(result,state=torch.cat((result['state'],hz),-1),privileged_state=torch.cat((result['privileged_state'],hz),-1))
        if getattr(self,'fullpath',None):
            feed=self.fullpath_feed;navi_a=info['navi_actor'] if getattr(self,'robust',None) else info['navi']
            est=info['odom_delay'][:,:3] if 'odom_delay' in info else self.data.qpos[ids,:3]
            rs=self.tracker.route_speed[ids];valid=self.tracker.valid[ids].float()[:,None]
            fa=feed.features(ids,est[:,:2],torch.atan2(navi_a[:,1,0],navi_a[:,0,0]),est[:,2],navi_a,rs)*valid
            ft=feed.features(ids,self.data.qpos[ids,:2],self._root_yaw(ids),self.data.qpos[ids,2],info['navi'],rs)*valid
            result=dict(result,state=torch.cat((result['state'],fa),-1),privileged_state=torch.cat((result['privileged_state'],ft),-1))
        if result['state'].shape[-1]!=self.observation_size or result['privileged_state'].shape[-1]!=self.privileged_observation_size:
            raise RuntimeError('Observation feature contract changed')
        for k,v in result.items():self.obs[k][ids]=v
        return result

    @torch.no_grad()
    def reset(self,env_ids=None,scene_ids=None,*,initial_pose=None,initial_velocity=None):
        ids=self.all_ids if env_ids is None else env_ids.long();n=len(ids)
        if n==0:return self.obs
        if getattr(self,'_style_age',None) is not None:self._style_age[ids]=0     # strided style pairs restart
        sgs_config=None
        if scene_ids is None and getattr(self,'sgs',None) is not None:
            # SGS: a configuration (scene x fixed start), re-weighted at every reset from the latest outcomes.
            cdf=self._sgs_probabilities().cumsum(0);cdf=cdf/cdf[-1]
            sgs_config=torch.searchsorted(cdf,self._rand((n,))).clamp_max(len(cdf)-1)
            scene_ids=sgs_config//self.sgs['K']
        elif scene_ids is None:
            cdf=self.probabilities.cumsum(0);cdf=cdf/cdf[-1]
            scene_ids=torch.searchsorted(cdf,self._rand((n,))).clamp_max(self.bank.count-1)
        if self.reactive_objects is not None:
            scene_ids,reactive_active,reactive_qpos=self.reactive_objects.sample(ids,scene_ids)
        fp_plan=None
        if getattr(self,'fullpath_feed',None) is not None:
            # a share of resets become full-path worlds: a random plan of the bank, its scene and its start pose. With
            # explicit scene_ids (evaluation) a world gets a plan only when the bank has one for its scene (the first
            # matching plan, or the one named by fullpath_eval_plan[env]).
            b=self.fullpath_bank
            if getattr(self,'fullpath_eval_plan',None) is not None:
                fp_plan=self.fullpath_eval_plan[ids].clone()
            else:
                fp_plan=torch.randint(b.P,(n,),device=self.device,generator=self.generator)
                fp_plan=torch.where(self._rand((n,))<self.fullpath_share,fp_plan,torch.full_like(fp_plan,-1))
                scene_ids=torch.where(fp_plan>=0,b.scene[fp_plan.clamp_min(0)],scene_ids)
        self.scene_ids[ids]=scene_ids
        qpos=self.init_q.expand(n,-1).clone();qpos[:,:2]+=self._rand((n,2),-1,1);qpos[:,2]=.8
        yaw=self._rand((n,),-np.pi/2,np.pi/2)
        quat=torch.stack(((yaw/2).cos(),torch.zeros_like(yaw),torch.zeros_like(yaw),(yaw/2).sin()),-1)
        if getattr(self,'sgs',None) is not None:
            self.sgs_env_config[ids]=-1 if sgs_config is None else sgs_config
            if sgs_config is not None and self.reactive_objects is not None:
                # A standing (reactive) episode replaced the drawn scene: its outcome (never a goal) must not be
                # recorded as a failure of that CAT/room configuration.
                self.sgs_env_config[ids]=torch.where(reactive_active,-1,sgs_config)
            if sgs_config is not None:
                # The configuration's fixed start (same distribution as the random draw above, frozen per slot).
                slot=sgs_config%self.sgs['K'];sc=sgs_config//self.sgs['K']
                qpos[:,:2]=self.init_q[:2]+self.sgs_xy[sc,slot];yaw=self.sgs_yaw[sc,slot]
                quat=torch.stack(((yaw/2).cos(),torch.zeros_like(yaw),torch.zeros_like(yaw),(yaw/2).sin()),-1)
        qpos[:,3:7]=self.math.quat_mul(qpos[:,3:7],quat)
        qpos[:,7:]=torch.maximum(torch.minimum(qpos[:,7:]*self._rand((n,29),.5,1.5),self.upper),self.lower)
        scenes=self.scene_ids[ids];room=~self.bank.reset_is_cat[scenes]
        position=self.bank.starts[scenes,:2]+qpos[:,:2]*self.bank.reset_xy_scale[scenes]
        yaw=self.bank.reset_yaws[scenes];q=torch.stack(((yaw/2).cos(),torch.zeros_like(yaw),torch.zeros_like(yaw),(yaw/2).sin()),-1)
        qpos[:,:2]=torch.where(room[:,None],position,qpos[:,:2])
        qpos[:,3:7]=torch.where(room[:,None],self.math.quat_mul(q,qpos[:,3:7]),qpos[:,3:7])
        if getattr(self,'side_levels',None) is not None:
            # Side-gap curriculum: a share of side-gap episodes start already sideways (+-90 deg +- 10 deg) and
            # lined up 0.35-0.6 m before the gap -- placed sideways the v7 policy still passed 0%, so RL needs
            # starts where success is reachable. The share falls as the curriculum stage rises.
            shares=self.config['side_gap_curriculum']['sideways_starts']
            share=float(shares[min(self.side_stage,len(shares)-1)])
            place=(self.side_levels[scenes]>=0)&(self._rand((n,))<share)
            if bool(place.any()):
                c=self.side_place[scenes];normal=torch.stack((c[:,2].cos(),c[:,2].sin()),-1);along=torch.stack((-normal[:,1],normal[:,0]),-1)
                back=c[:,3:4]+self._rand((n,1),.35,.6)
                xy=c[:,:2]-back*normal+along*self._rand((n,1),-.04,.04)
                side=torch.where(self._rand((n,))<.5,-1.,1.)
                yaw=c[:,2]+side*np.pi/2+self._rand((n,),-np.pi/18,np.pi/18)
                quat=torch.stack(((yaw/2).cos(),torch.zeros_like(yaw),torch.zeros_like(yaw),(yaw/2).sin()),-1)
                qpos[:,:2]=torch.where(place[:,None],xy,qpos[:,:2]);qpos[:,3:7]=torch.where(place[:,None],quat,qpos[:,3:7])
            self.side_placed[ids]=place
        if self.operator_speed:
            op=self.operator_speed;nominal=float(op['nominal'])
            far=self._op_sample(n);near=torch.minimum(self._op_sample(n),far);use=self._rand((n,))<float(op['near_share'])
            if float(op.get('nominal_share',0.))>0:
                # A share of episodes at near-nominal speed (anchored), so the other skills keep their teacher.
                nominal_=self._rand((n,))<float(op['nominal_share'])
                far=torch.where(nominal_,self._rand((n,),max(.45,float(op['min'])),float(op['max'])),far)
                near=torch.where(nominal_,far,near);use=use&~nominal_
            self.op_far[ids]=far;self.op_near[ids]=near;self.op_use_near[ids]=use;self.op_speed[ids]=far;self.op_speed_ema[ids]=far
            self.op_vel_ema[ids]=0.;self.op_over_ema[ids]=0.
            if getattr(self,'op_arrived',None) is not None:self.op_arrived[ids]=False
            if op.get('resample'):self.op_timer[ids]=self._rand((n,),float(op['resample'][0]),float(op['resample'][1]))
            slowest=torch.where(use,near,far)
            self.op_length_scale[ids]=(nominal/slowest).clamp(1.,float(op['length_scale_max']))
            self.anchor_free[ids]=(slowest<float(op['anchor_free_below']))|self.op_gap_scene[scenes]
            rest=torch.zeros(n,dtype=torch.bool,device=self.device)
            if float(op['rest_start_share'])>0 and getattr(self,'side_levels',None) is not None:
                # At rest at the gap: half just before the entrance (facing it or sideways), half inside (sideways),
                # so entering does not depend on momentum. A colliding pose is replaced by the reset bank below.
                rest=(self.side_levels[scenes]>=0)&(self._rand((n,))<float(op['rest_start_share']))
                if bool(rest.any()):
                    c=self.side_place[scenes];normal=torch.stack((c[:,2].cos(),c[:,2].sin()),-1)
                    inside=self._rand((n,))<.5
                    if op.get('rest_fix'):
                        # Inside only where a sideways body clears both walls; the nominal pose (no joint scaling), so the
                        # hands hang clear at the mouth of a narrow gap instead of colliding and being replaced.
                        inside=inside&(self.side_width[scenes]>=.5)
                    back=torch.where(inside,c[:,3]*self._rand((n,),-.5,.5),c[:,3]+self._rand((n,),.05,.3))
                    xy=c[:,:2]-back[:,None]*normal
                    sideways=inside|(self._rand((n,))<.5);side=torch.where(self._rand((n,))<.5,-1.,1.)
                    yaw=c[:,2]+torch.where(sideways,side*np.pi/2,0.)+self._rand((n,),-np.pi/36,np.pi/36)
                    quat=torch.stack(((yaw/2).cos(),torch.zeros_like(yaw),torch.zeros_like(yaw),(yaw/2).sin()),-1)
                    qpos[:,:2]=torch.where(rest[:,None],xy,qpos[:,:2]);qpos[:,3:7]=torch.where(rest[:,None],quat,qpos[:,3:7])
                    if op.get('rest_fix'):
                        qpos[:,7:]=torch.where(rest[:,None],self.init_q[7:].expand(n,-1),qpos[:,7:])
            self.op_rest[ids]=rest
        seeded=torch.zeros(n,dtype=torch.bool,device=self.device)
        if self.raised_reset_fraction:
            seeded=self.raised_reset_eligible[scenes]&(self._rand((n,))<self.raised_reset_fraction)
            pick=torch.randint(self.raised_reset_pool.shape[1],(n,),generator=self.generator,device=self.device)
            qpos=torch.where(seeded[:,None],self.raised_reset_pool[scenes,pick],qpos)
        if self.reactive_objects is not None and not self.reactive_objects.nominal_reset:
            qpos=torch.where(reactive_active[:,None],reactive_qpos,qpos)
        if self.reactive_objects is not None:
            self.reactive_spot[ids]=qpos[:,:2]   # the standing spot; leaving it is measured, not rewarded
            self.reactive_air[ids]=0
            self.reactive_settle_at[ids]=int((self.reactive_stationary or SHADOW_STATIONARY)['grace_steps'])
            self.reactive_settled[ids]=False;self.reactive_calm[ids]=0
        if fp_plan is not None and getattr(self,'fullpath_eval_plan',None) is None:
            fpw=fp_plan>=0
            if self.reactive_objects is not None:
                fpw=fpw&~reactive_active;fp_plan=torch.where(fpw,fp_plan,torch.full_like(fp_plan,-1))
            if bool(fpw.any()):
                start=self.fullpath_bank.qpos[fp_plan.clamp_min(0),0]
                qpos=torch.where(fpw[:,None],start,qpos)
        if initial_pose is not None:
            if initial_pose.shape != (n, 36) or initial_velocity is None or initial_velocity.shape != (n, 35):
                raise ValueError("A prescribed reset needs one pose and velocity per world")
            qpos = initial_pose
            if self.raised_reset_fraction:
                raised = torch.isclose(self.raised_reset_pool[scenes], qpos[:, None], rtol=0., atol=2e-6).all(-1)
                seeded = self.raised_reset_eligible[scenes] & raised.any(-1)
        self.sim.reset_data(ids)
        self.data.qpos[ids]=qpos;self.data.qvel[ids]=0.;self.data.qvel[ids,:6]=self._rand((n,6),-.5,.5)
        if self.raised_reset_fraction:
            self.data.qvel[ids]=torch.where(seeded[:,None],0.,self.data.qvel[ids])
        if self.operator_speed:
            self.data.qvel[ids]=torch.where(self.op_rest[ids][:,None],0.,self.data.qvel[ids])
        if self.reactive_objects is not None:
            self.data.qvel[ids]=torch.where(reactive_active[:,None],0.,self.data.qvel[ids])
        if initial_pose is not None:
            self.data.qvel[ids] = initial_velocity
        self.data.ctrl[ids]=qpos[:,7:];self.sim.forward(ids)
        if self.reactive_objects is not None and self.reactive_objects.nominal_reset and bool(reactive_active.any()):
            # Aim the first object at where the hand IS in the ordinary reset pose.
            self.reactive_objects.rearm(self.data,ids[reactive_active],self.reactive_objects.sampling_generator)
        replaced=torch.zeros(n,dtype=torch.bool,device=self.device)
        if self.collision is not None:
            reset_regions=self.collision(scenes,_selected_data(self.data,ids))
            replaced=reset_regions.any(-1)
            if self.raised_reset_fraction and bool((replaced&seeded).any()):
                raise RuntimeError('Certified raised reset failed runtime collision check')
            pick=torch.randint(self.bank.reset_pool.shape[1],(n,),generator=self.generator,device=self.device)
            qpos=torch.where(replaced[:,None],self.bank.reset_pool[scenes,pick],qpos)
            self.data.qpos[ids]=qpos;self.data.ctrl[ids]=qpos[:,7:];self.sim.forward(ids)
        # Logging only: observe the actual post-replacement reset with the
        # existing detector. Never reuse the rejected pose as trial evidence.
        if not hasattr(self, 'acceptance_reset_regions'):
            self.acceptance_reset_regions=torch.zeros((self.num_envs,6),dtype=torch.bool,device=self.device)
        self.acceptance_reset_regions[ids]=(self.collision(scenes,_selected_data(self.data,ids))
            if self.collision is not None else False)
        defaults={'step':torch.zeros(n,dtype=torch.long,device=self.device),
            **({'goal_steps':torch.zeros(n,dtype=torch.long,device=self.device)} if self.config.get('goal_hold_seconds') else {}),
            'wrapper_steps':torch.zeros(n,dtype=torch.long,device=self.device),'push_step':torch.zeros(n,dtype=torch.long,device=self.device),
            'motor_targets':self.nominal.expand(n,-1).clone(),'last_act':torch.zeros((n,29),device=self.device),
            'last_last_act':torch.zeros((n,29),device=self.device),'last_joint_vel':torch.zeros((n,29),device=self.device),
            'navi':torch.eye(3,device=self.device).expand(n,-1,-1).clone(),
            'pelvis_rpy':torch.zeros((n,3),device=self.device),'torso_rpy':torch.zeros((n,3),device=self.device),
            'torso_angvel':torch.zeros((n,3),device=self.device),'stop_timestep':torch.full((n,),100,dtype=torch.long,device=self.device),
            'gait':torch.zeros((n,2),device=self.device),'odom_delay':qpos[:,:7].clone(),
            'previous_upper':self.nominal[12:].expand(n,-1).clone(),'previous_previous_upper':self.nominal[12:].expand(n,-1).clone()}
        if self.raised_reset_fraction:
            defaults['hand_raised_seeded']=seeded
            # Match controller memory to the physical reset; no fictitious
            # acceleration impulse or slew-limited return from nominal memory.
            defaults['motor_targets']=torch.where(seeded[:,None],qpos[:,7:],defaults['motor_targets'])
            for key in ('previous_upper','previous_previous_upper'):
                defaults[key]=torch.where(seeded[:,None],qpos[:,19:],defaults[key])
            action=torch.zeros_like(defaults['last_act'])
            action[:,12:]=(qpos[:,19:]-self.nominal[12:])/self.upper_action_scales
            if bool((action[seeded,12:].abs()>1.+1e-6).any()):
                raise ValueError('Raised reset is outside the commandable action set')
            action.clamp_(-1.,1.)
            for key in ('last_act','last_last_act'):
                defaults[key]=torch.where(seeded[:,None],action,defaults[key])
        if self.reactive_objects is not None and not self.reactive_objects.nominal_reset:
            defaults['motor_targets']=torch.where(reactive_active[:,None],qpos[:,7:],defaults['motor_targets'])
            for key in ('previous_upper','previous_previous_upper'):
                defaults[key]=torch.where(reactive_active[:,None],qpos[:,19:],defaults[key])
            action=torch.zeros_like(defaults['last_act'])
            action[:,12:]=(qpos[:,19:]-self.nominal[12:])/self.upper_action_scales
            for key in ('last_act','last_last_act'):
                defaults[key]=torch.where(reactive_active[:,None],action,defaults[key])
        defaults['push_interval']=torch.round(self._rand((n,),*_get(self.config,'push_config.interval_range',[5.,10.]))/self.dt).long()
        frequency=self._rand((n,),*_get(self.config,'gait_config.freq_range',[1.3,1.5]))
        defaults['phase_dt']=2*torch.pi*self.dt*frequency
        if self.config.get('cadence'):
            c=self.config['cadence']
            defaults['base_freq']=frequency
            defaults['cadence_noise']=self._rand((n,),1.-float(c['noise']),1.+float(c['noise']))
        left=torch.rand((n,),device=self.device,generator=self.generator)<.5
        defaults['phase']=torch.where(left[:,None],qpos.new_tensor([0.,np.pi]),qpos.new_tensor([np.pi,0.]))
        defaults['foot_height']=self._rand((n,),*_get(self.config,'gait_config.foot_height_range',[.07,.07]))
        defaults['progress_ema']=torch.zeros(n,device=self.device)
        if self.refusal_training:
            for name in ('refusal_progress_m', 'refusal_clock_s', 'refusal_travel_m'):
                defaults[name] = torch.zeros(n, device=self.device)
        defaults['goal_prev']=torch.zeros(n,dtype=torch.bool,device=self.device)
        defaults['kp']=self._rand((n,),*_get(self.config,'dm_rand_config.kp_range',[.75,1.25])) if _get(self.config,'dm_rand_config.enable_pd',True) else torch.ones(n,device=self.device)
        defaults['kd']=self._rand((n,),*_get(self.config,'dm_rand_config.kd_range',[.75,1.25])) if _get(self.config,'dm_rand_config.enable_pd',True) else torch.ones(n,device=self.device)
        defaults['rfi']=self._rand((n,29),*_get(self.config,'dm_rand_config.rfi_lim_range',[.5,1.5]))*float(_get(self.config,'dm_rand_config.rfi_lim',.1))*self.torque_limit
        if not _get(self.config,'dm_rand_config.enable_rfi',True):defaults['rfi'].zero_()
        if getattr(self,'robust',None):
            r=self._robust_scale();rb=self.robust
            sub=int(round(float(rb.get('action_latency_ms',0.))/1000./(self.dt/self.n_substeps)*r))
            defaults['latency_substeps']=torch.randint(0,sub+1,(n,),device=self.device,generator=self.generator)
            lo,hi=(int(v) for v in rb.get('pose_period_steps',[5,5]))
            hi=int(round(5+(hi-5)*r));lo=int(round(5+(lo-5)*r))
            defaults['pose_period']=torch.randint(lo,hi+1,(n,),device=self.device,generator=self.generator)
            tilt,myaw,offset=(float(v) for v in rb.get('mount',[0.,0.,0.]))
            defaults['mount_quat']=self._small_rotation(n,np.radians(tilt)*r,np.radians(myaw)*r)
            defaults['mount_offset']=torch.randn((n,3),device=self.device,generator=self.generator)*offset*r
            defaults['navi_actor']=defaults['navi'].clone()
            defaults['pose_error']=torch.zeros((n,4),device=self.device);defaults['pose_error'][:,0]=1.
            # Constant per-episode torque offset (PBHC's "RAO"): U(+-torque_offset) x torque limit per joint.
            defaults['torque_offset']=self._rand((n,29),-1.,1.)*float(rb.get('torque_offset',0.))*r*self.torque_limit
        if getattr(self,'robust',None) or getattr(self,'upper_average',False):
            # Targets issued 2 and 3 control periods ago (latency up to 40 ms, two-target upper average).
            defaults['motor_targets_prev']=defaults['motor_targets'].clone()
            defaults['motor_targets_prev2']=defaults['motor_targets'].clone()
        for k,v in defaults.items():self._put(self.info,k,ids,v)
        if getattr(self,'_dr_views',None):
            # Friction of the foot-floor contact pairs (tangential slots) and every body's mass, per episode.
            r=self._robust_scale()
            def factor(shape,key):
                lo,hi=(float(v) for v in self.robust[key])
                return 1.+(self._rand(shape,lo,hi)-1.)*r
            if 'pair_friction' in self._dr_views:
                f=factor((n,),'friction')
                self._dr_views['pair_friction'][ids,:,:2]=self._dr_default['pair_friction'][None,:,:2]*f[:,None,None]
            if 'body_mass' in self._dr_views:
                nb=self._dr_default['body_mass'].shape[-1]
                self._dr_views['body_mass'][ids]=self._dr_default['body_mass'][None]*factor((n,nb),'mass')
            if 'body_ipos' in self._dr_views:
                # Torso centre-of-mass offset (BeyondMimic / PBHC): U(+-com) per axis, per episode.
                half=torch.tensor([float(v) for v in self.robust['com']],device=self.device)
                offset=self._rand((n,3),-1.,1.)*half*r
                self._dr_views['body_ipos'][ids,self.torso_body]=self._dr_default['body_ipos'][self.torso_body][None]+offset
        if getattr(self,'robust',None):
            estimate,_=self._pose_estimate(qpos[:,:7],ids)
            self._put(self.info,'odom_delay',ids,estimate)
        self._navigation(ids,reset=True)
        if self.config.get('heading_command'):
            if getattr(self,'psi_ref',None) is None:
                self.psi_ref=torch.zeros(self.num_envs,device=self.device)
            q=self.data.qpos[ids,3:7]
            self.psi_ref[ids]=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
        if getattr(self,'_turning',None) is not None:
            self._turning[ids]=False
        teleop=self.config.get('teleop')
        if teleop:
            if getattr(self,'joystick_mask',None) is None:
                self.joystick=torch.zeros((self.num_envs,2),device=self.device)
                self.joystick_mask=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
                self._teleop_timer=torch.zeros(self.num_envs,device=self.device)
            eligible=self.navigation['enabled'][ids]
            fraction=torch.full((n,),float(teleop['fraction']),device=self.device)
            if teleop.get('cat_scenes'):
                # Keyboard practice around CAT obstacles too (before: rooms and the flat scene only, so a CAT
                # expert never drove a beam, hurdle or gap by joystick).
                cat=self.bank.is_cat[self.scene_ids[ids]]
                eligible=eligible|cat
                if 'cat_fraction' in teleop:   # keep most CAT practice field-driven (the traversal skill)
                    fraction=torch.where(cat,float(teleop['cat_fraction']),fraction)
            self.joystick_mask[ids]=(self._rand((n,))<fraction)&eligible
            if self.reactive_objects is not None:
                # A standing-object episode is never a keyboard episode: its heading reference must not turn
                # (a resampled heading made the robot rotate in place, 0.5 rad/s, and leave its spot).
                self.joystick_mask[ids]&=~self.reactive_objects.state['active'][ids]
            self.joystick[ids]=0.;self._teleop_timer[ids]=0.
            if teleop.get('mode') in ('body','heading'):
                if getattr(self,'joystick_body',None) is None:
                    self.joystick_body=torch.zeros((self.num_envs,3),device=self.device)
                    self.joystick_yaw=torch.zeros(self.num_envs,device=self.device)
                self.joystick_body[ids]=0.;self.joystick_yaw[ids]=0.
        if hasattr(self, 'speed_state'):
            from .speed_curriculum import reset as reset_speed
            reset_speed(self.speed_state,ids,self.navigation['progress_m'][ids])
        positions=self._poses(ids);gf,bf,sdf,command=self._fields(positions,qpos[:,:2],ids)
        # Original reset normalizes before deriving command; rooms override it.
        gf=gf/(torch.linalg.vector_norm(gf,dim=-1,keepdim=True)+1e-6)
        bf=bf/(torch.linalg.vector_norm(bf,dim=-1,keepdim=True)+1e-6)
        normalized_command=self.math.compute_cmd_from_rtf(gf[:,1],gf[:,[0,3,4,5,6]],bf[:,[0,3,4,5,6]])
        if self.operator_speed:normalized_command=self._operator_command(gf,bf,ids)
        command=torch.where(self.navigation['enabled'][ids,None],command,normalized_command)
        for k,v in dict(gf=gf,bf=bf,sdf=sdf,gf_delay=gf,bf_delay=bf,sdf_delay=sdf,positions=positions,
                        velocities=torch.zeros_like(positions),command=command,command_delay=command,last_command=torch.zeros_like(command)).items():
            self._put(self.info,k,ids,v)
        if hasattr(self, 'speed_state'):
            from .speed_curriculum import speed_limit, standing_phase
            _,_,hold=speed_limit(self.speed_state,{k:v[ids] for k,v in self.contrast.items()},ids,self.dt)
            values=standing_phase(self.info['command'][ids],self.info['command_delay'][ids],
                self.info['stop_timestep'][ids],self.info['phase'][ids],self.info['gait'][ids],hold)
            for key,value in zip(('command','command_delay','stop_timestep','phase','gait'),values):
                self.info[key][ids]=value
        if self.reactive_objects is not None:
            from .speed_curriculum import standing_phase as _stance
            standing=self.reactive_objects.state['active'][ids]&~self.reactive_objects.state['walking'][ids]
            values=_stance(self.info['command'][ids],self.info['command_delay'][ids],self.info['stop_timestep'][ids],self.info['phase'][ids],self.info['gait'][ids],standing)
            for key,value in zip(('command','command_delay','stop_timestep','phase','gait'),values):
                self.info[key][ids]=value
        keys=('goal_reached','raw_goal','outside_bounds','fall','obstacle','self_contact','hand_self_contact','reactive_left_spot','reactive_feet_violation','numerical','hand_violation','elbow_violation','body_collision','reset_replaced',
              'body_collision_feet','body_collision_legs','body_collision_trunk','body_collision_head','body_collision_arms','body_collision_hands')
        if self.config.get('route_recovery'):keys+=('route_lost',)
        if self.config.get('hand_body_contact'):keys+=('hand_body_contact',)
        for k in keys:self._put(self.episode,k,ids,replaced if k=='reset_replaced' else torch.zeros(n,dtype=torch.bool,device=self.device))
        self._put(self.info,'minimum_episode_hand_clearance',ids,sdf[:,5:7,0].amin(-1))
        from .response_split import initial, advance, PREFIX
        response_state = initial(self.data.qpos[ids,:3])
        advance(response_state, positions[:,5:7], self.data.qpos[ids,:3], sdf[:,5:7,0],
                bf[:,5:7], torch.zeros(n,dtype=torch.bool,device=self.device))
        for key, value in response_state.items():
            self._put(self.info, PREFIX+key, ids, value)
        self.episode['outside_bounds'][ids]=self._goal_status(ids)[2]
        if hasattr(self, 'tolerance_state'):
            self.tolerance_episode_rung[ids]=self.tolerance_state['stage']
            self.tolerance_zone_steps[ids]=0
        self.outcome_counted[ids]=False;self.zone_steps[ids]=0;self.episode_reward[ids]=0
        self.info['energy_j'][ids]=0;self.info['energy_steps'][ids]=0
        if getattr(self,'balance_settings',None) is not None:self.balance_streak[ids]=0
        if self.tracker is not None:
            op=self.op_speed[ids] if self.operator_speed else torch.full((n,),.525,device=self.device)
            self.tracker.reset(ids,self.data.qpos[ids,:2],self._root_yaw(ids),sample_dir=self._track_dir,op_speed=op,
                               room_scene=~self.bank.is_cat[self.scene_ids[ids]],
                               hold=reactive_active if self.reactive_objects is not None else None)
            if getattr(self,'fullpath_feed',None) is not None:
                from .tracking import SOURCES as _S
                t=self.tracker;plan_src=_S.index('plan')
                fp=fp_plan if fp_plan is not None else torch.full((n,),-1,dtype=torch.long,device=self.device)
                fp=torch.where(t.still[ids],torch.full_like(fp,-1),fp)
                self.fullpath_feed.assign(ids,fp)
                has=fp>=0
                t.source[ids]=torch.where(has,torch.full_like(t.source[ids],plan_src),t.source[ids])
                # moving plan worlds without a full plan: no reference (the reactive mode of the same network)
                drop=(t.source[ids]==plan_src)&~has&~t.still[ids]
                t.source[ids]=torch.where(drop,torch.full_like(t.source[ids],_S.index('none')),t.source[ids])
                if bool(has.any()):
                    t.route_speed[ids]=torch.where(has,self.op_speed[ids] if self.operator_speed else t.route_speed[ids],t.route_speed[ids])
            self._replan(ids,fresh_obs=False)
        self._observe(ids,self.sim.contact_flags(self.contact_pairs)[ids,:2])
        return self.obs

    def _crossed(self,positions,ids):
        scenes=self.scene_ids[ids]
        plane=positions[...,0]>1.5
        ground=self.config.get('goal_ground')
        if ground:
            # Ground-projected goal: across = within cross_radius of the goal xy (pelvis and feet for success).
            plane=torch.linalg.vector_norm(positions[...,:2]-self.bank.goals[scenes,None,:2],dim=-1)<=float(ground['cross_radius'])
        goal=torch.linalg.vector_norm(positions[...,:2]-self.bank.goals[scenes,None,:2],dim=-1)<=.5
        crossed=torch.where(self.bank.crossed_is_plane[scenes,None],plane,goal)
        navigation=~self.navigation['enabled'][ids]|(self.navigation['route_complete'][ids]&~self.navigation['violation'][ids])
        return crossed&navigation[:,None]

    def _goal_status(self,ids):
        scenes=self.scene_ids[ids];root=self.data.qpos[ids,:3];feet=self.info['positions'][ids,3:5]
        origin=self.bank.origins[scenes];extent=origin+(self.bank.shapes[scenes]-1)*self.bank.dxs[scenes,None]
        points=torch.cat((root[:,None],feet),1)
        lateral=((points[:,:,1]<origin[:,None,1])|(points[:,:,1]>extent[:,None,1])).any(-1)
        xy=((root[:,:2]<origin[:,:2])|(root[:,:2]>extent[:,:2])).any(-1)
        outside=self.episode['outside_bounds'][ids]|torch.where(self.bank.crossed_is_plane[scenes],lateral,xy)
        raw=self._crossed(points,ids).all(-1)&~xy
        return raw&~outside,raw,outside

    def _termination(self,regions,contacts):
        i=self.info;threshold=-float(_get(self.config,'term_collision_threshold',.04));grace=i['step']>=50
        fields=(i['sdf']<threshold).flatten(1).any(-1)&grace
        elbows=(i['elbow_clearance']<threshold).any(-1)&grace&bool(_get(self.config,'terminate_on_elbow_collision',True))
        self_contact=contacts[:,2:5].any(-1)&grace
        hand_self_contact=(contacts[:,5:5+self.hand_pair_count].any(-1) if self.hand_pair_count else torch.zeros_like(grace))&grace
        fall=(self._sensor('upvector_pelvis',self.all_ids)[:,2]<0)|(i['positions'][:,0,2]<.7)
        numerical=torch.isnan(self.data.qpos).any(-1)|torch.isnan(self.data.qvel).any(-1)
        root=self.navigation['enabled']&self.navigation['violation'];body=regions.any(-1)
        if getattr(self,'joystick',None) is not None:   # teleop leaves the route on purpose
            mask=getattr(self,'joystick_mask',None)
            root=torch.zeros_like(root) if mask is None else root&~mask
        obstacle=fields|elbows|root|body;done=fall|self_contact|numerical|obstacle
        self._soft_contact=None
        if self.config.get('contact_penalty') is not None:
            # Contact curriculum (narrow-passage specialist, phase 1): only HAND contact (hand proxy shapes or the
            # hand envelope) ends the episode; any other touch costs contact_penalty per step instead, so the
            # sidestep can be learned by correcting small bumps (with every touch terminal, narrow-gap success
            # stayed at 0-1% and RL had nothing to reinforce). The episode flags still record the touch, so
            # success stays strict: a touched episode is never a clean goal.
            hands=regions[:,5]|((i['sdf'][:,5:7]<threshold).flatten(1).any(-1)&grace)
            done=fall|self_contact|numerical|hands
            self._soft_contact=obstacle&~hands
        elif self.config.get('passage_soft_contact') is not None and bool(self.soft_passage_scene.any()):
            # Room passages (E3): only a hand contact, or the root leaving the navigation corridor (which would also stop
            # the route command for good), ends the episode; any other touch costs passage_soft_contact per step. With
            # every touch terminal and ~+9 per step earned standing still, the policies learned never to enter narrow
            # cabinet passages (refused 90%) although being inside paid more per step (13.5 vs 9.3): one touch forfeited
            # the stream. Episode flags still record the touch, so success stays strict.
            passage=self.soft_passage_scene[self.scene_ids]
            hands=regions[:,5]|((i['sdf'][:,5:7]<threshold).flatten(1).any(-1)&grace)
            done=torch.where(passage,fall|self_contact|numerical|hands|root,done)
            self._soft_contact=passage&(fields|elbows|body)&~hands&~root
        if _get(self.config,'terminate_on_hand_self_contact',False):done=done|hand_self_contact
        recovery=self.config.get('route_recovery')
        route_lost=None
        if recovery:
            route_lost=self.navigation['enabled']&(self.navigation['blocked_run']*self.dt>float(recovery['lost_seconds']))
            done=done|route_lost
        active=self.reactive_objects.state['active'] if self.reactive_objects is not None else torch.zeros_like(grace)
        self.reactive_root_displacement=torch.linalg.vector_norm(i['positions'][:,1,:2]-self.reactive_spot,dim=-1)*active
        walking=self.reactive_objects.state['walking'] if self.reactive_objects is not None else torch.zeros_like(grace)
        stationary=getattr(self,'reactive_stationary',None)
        if self.reactive_objects is not None:
            # Feet-planted rule for standing episodes. Enforced with config reactive_stationary; otherwise run in shadow
            # mode with the default thresholds -- measured only (telemetry), no termination, standing spot untouched -- so
            # runs without the rule report how far their feet move.
            # The reset throws the base (+-0.5 m/s): spots are taken once the robot has settled (grace_steps), then a
            # foot off the floor for more than air_steps steps, a foot more than feet_m from its spot, or (enforced
            # rule) the pelvis more than root_m away is a violation. Feet = observed sites 3, 4 (left_foot, right_foot).
            # A training push (up to 1 m/s) can need recovery steps: the rule is suspended after one and the spots are
            # re-taken once the robot is calm again, so only stepping by choice is a violation.
            rule=stationary or SHADOW_STATIONARY
            standing=active&~walking
            pushed=getattr(self,'_push_signal',None)
            if pushed is not None:
                hit=standing&pushed
                self.reactive_settle_at=torch.where(hit,i['step']+int(rule.get('push_recover_steps',25)),self.reactive_settle_at)
                self.reactive_settled&=~hit
            calm=(torch.linalg.vector_norm(self.data.qvel[:,:2],dim=-1)<.15)&contacts[:,0:2].all(-1)
            self.reactive_calm=torch.where(calm,self.reactive_calm+1,torch.zeros_like(self.reactive_calm))
            late=i['step']>=self.reactive_settle_at+int(rule.get('settle_wait_steps',100))
            settling=standing&~self.reactive_settled&(i['step']>=self.reactive_settle_at)&((self.reactive_calm>=10)|late)
            self.reactive_settled|=settling
            after=standing&self.reactive_settled&~settling
            self.reactive_feet_spot=torch.where(settling[:,None,None],i['positions'][:,3:5,:2],self.reactive_feet_spot)
            feet_moved=torch.nan_to_num(torch.linalg.vector_norm(i['positions'][:,3:5,:2]-self.reactive_feet_spot,dim=-1).amax(-1),nan=0.,posinf=0.,neginf=0.)
            self.reactive_air=torch.where(contacts[:,0:2]|~after[:,None],torch.zeros_like(self.reactive_air),self.reactive_air+1)
            lifted=(self.reactive_air>int(rule['air_steps'])).any(-1)
            slid=feet_moved>float(rule['feet_m'])
            if stationary:
                self.reactive_spot=torch.where(settling[:,None],i['positions'][:,1,:2],self.reactive_spot)
                self.reactive_root_displacement=torch.linalg.vector_norm(i['positions'][:,1,:2]-self.reactive_spot,dim=-1)*active
                drifted=self.reactive_root_displacement>float(rule['root_m'])
            else:
                drifted=torch.zeros_like(slid)
            violation=after&(lifted|slid|drifted)
            reactive_feet_violation=violation
            if stationary:
                reactive_left_spot=violation
                done=done|reactive_left_spot
            else:
                reactive_left_spot=standing&(self.reactive_root_displacement>float(_get(self.config,'reactive_spot_radius',.3)))
            # Merged into this step's telemetry by _rewards (which runs next and replaces self.telemetry). Per step;
            # with the rule enforced a violation ends the episode, in shadow mode it persists while the feet stay away.
            self._stationary_telemetry=dict(reactive_end_lift=(after&lifted).float(),reactive_end_slide=(after&slid&~lifted).float(),
                                            reactive_end_drift=(after&drifted&~lifted&~slid).float(),reactive_violation=violation.float(),
                                            reactive_settled=after.float(),reactive_feet_moved_m=feet_moved*after)
        else:
            reactive_left_spot=active&~walking&(self.reactive_root_displacement>float(_get(self.config,'reactive_spot_radius',.3)))
            reactive_feet_violation=torch.zeros_like(reactive_left_spot)
        flags=dict(reactive_feet_violation=reactive_feet_violation,fall=fall,obstacle=obstacle,self_contact=self_contact,hand_self_contact=hand_self_contact,reactive_left_spot=reactive_left_spot,numerical=numerical,body_collision=body,
                   hand_violation=(i['sdf'][:,5:7]<threshold).flatten(1).any(-1)&grace,elbow_violation=elbows)
        if route_lost is not None:flags['route_lost']=route_lost
        if self.hand_body_region is not None:flags['hand_body_contact']=contacts[:,self.hand_body_start:].any(-1)&grace
        for k,v in flags.items():self.episode[k]|=v
        for index,region in enumerate(('feet','legs','trunk','head','arms','hands')):
            self.episode['body_collision_'+region]|=regions[:,index]
        clean,raw,outside=self._goal_status(self.all_ids);self.episode['outside_bounds']=outside
        self.episode['goal_reached']|=clean&~done;self.episode['raw_goal']|=raw&~done
        if self.collision is not None:self.episode['goal_reached']&=~done
        return done,flags

    def _style_features(self):
        """89-D motion features for the style discriminators (layout of the motion library)."""
        from .style_prior import robot_features, KEY_SITES, KEY_BODIES
        if not hasattr(self,'_style_ids'):
            self._style_ids=(torch.tensor([self.model.site(n).id for n in KEY_SITES],device=self.device),
                             torch.tensor([self.model.body(n).id for n in KEY_BODIES],device=self.device))
        s,b=self._style_ids;d=self.data
        xmat=d.xmat.reshape(self.num_envs,-1,3,3)[:,self.pelvis_body]
        return robot_features(d.qpos[:,:36],d.qvel[:,:35],d.site_xpos[:,s],d.xpos[:,b],xmat)

    def _rewards(self,action,contacts):
        if not getattr(self,'fullpath',None):
            return self._rewards_base(action,contacts)
        # Plan-relative clearance (S3): on a world following a full plan, the field/clearance costs only see clearance
        # below min(planned clearance - tol, floor) at each body point; above it the point reads as free (1 m). The
        # unmasked values stay available to the reflex (self._fp_sdf_true) and to termination (computed before).
        i=self.info;feed=self.fullpath_feed;fp=self.fullpath
        planned,_,_=feed.planned(self.all_ids)
        planned=planned.clone();planned[:,5:7]-=self.hand_radii
        on=(feed.plan>=0)&self.tracker.valid
        tol=float(fp.get('tol',.03));floor=float(fp.get('floor',.02))
        thr=torch.minimum(planned-tol,torch.full_like(planned,floor))
        sdf_true=i['sdf'];elbow_true=i['elbow_clearance']
        self._fp_sdf_true=sdf_true;self._fp_planned=planned;self._fp_on=on
        if bool(on.any()) and fp.get('plan_relative',True):
            masked=sdf_true.clone();k=min(masked.shape[1],thr.shape[1])
            free=on[:,None]&(sdf_true[:,:k,0]>=thr[:,:k])
            masked[:,:k,0]=torch.where(free,torch.ones_like(masked[:,:k,0]),masked[:,:k,0])
            i['sdf']=masked
            i['elbow_clearance']=torch.where(on[:,None]&(elbow_true>=floor),torch.ones_like(elbow_true),elbow_true)
        try:
            return self._rewards_base(action,contacts)
        finally:
            i['sdf']=sdf_true;i['elbow_clearance']=elbow_true

    def _rewards_base(self,action,contacts):
        i=self.info;d=self.data
        from .passage_rewards import blended_sdf_knee
        sdf_knee = (blended_sdf_knee(self.bank.contrast, self.scene_ids, self.contrast)
                    if getattr(self.bank, 'has_sdf_reward_overrides', False) else None)
        heading=self.config.get('heading_align');heading_sdf=None;heading_margins=(.05,.15)
        if heading:
            # Counterfactual shoulder probes at shoulder height, sampled from the static bank only:
            # moving (analytic/reactive) objects live in standing scenes where move=0 zeroes the
            # term anyway. Reward-only -- these never enter observations, so obs dims are unchanged.
            cmd=i['command'][:,1:3];norm=torch.linalg.vector_norm(cmd,dim=-1,keepdim=True)
            direction=torch.where(norm>0,cmd/norm.clamp_min(1e-30),torch.zeros_like(cmd))
            # Several lookaheads (side-gap curriculum): the forward bonus used to stop only 0.3 m before a gap too
            # narrow to face, so the robot arrived facing forward (82%) and never turned. On the 2-D blocking
            # footprint (heading['blocking']) a beam at shoulder height does not count as "too narrow".
            blocking=self._blocking() if heading.get('blocking') else None
            def clearance(points):
                if blocking is not None:
                    return blocking.sample(points[...,:2],self.scene_ids)[0]
                return self.bank.sample('sdf',points,self.scene_ids).reshape(points.shape[0],-1)
            parts=[]
            for lookahead in heading.get('lookaheads',[heading['lookahead']]):
                probes=self.math.heading_probe_points(i['positions'][:,1,:2],direction,i['positions'][:,9:11,2].mean(-1),
                    half_width=float(heading['half_width']),lookahead=float(lookahead))
                parts.append(clearance(probes))
                hand=heading.get('hand_probe')
                if hand:
                    hands=self.math.heading_probe_points(i['positions'][:,1,:2],direction,i['positions'][:,5:7,2].mean(-1),
                        half_width=float(hand['half_width']),lookahead=float(lookahead))
                    parts.append(clearance(hands)-float(hand['radius']))
            heading_sdf=torch.cat(parts,-1)
            self._heading_sdf=heading_sdf     # reused by the style-prior gates
            heading_margins=tuple(float(m) for m in heading['margins'])
        facing_yaw=torch.atan2(i['navi'][:,1,0],i['navi'][:,0,0])
        reward_command=i['command']
        if self.config.get('safe_tracking'):
            # Reward the command minus its component into nearby obstacles (pelvis, hands, knees,
            # shoulders): driven at a table, stopping or sliding along it is what earns the reward.
            points=[1,5,6,7,8,9,10]
            if self._commanded_blocking():
                # Only what blocks the body band repels: the 3-D field's horizontal part, rescaled to unit
                # length, read a beam overhead / a hurdle underfoot as a wall ahead (target: stop).
                distance,away=self._blocking_probes(i['positions'][:,points,:2],reward_command[:,1:3],self.scene_ids)
            else:
                away=i['bf'][:,points,:2];away=away/(torch.linalg.vector_norm(away,dim=-1,keepdim=True)+1e-9)
                distance=i['sdf'][:,points,0]
            target=self.math.safe_velocity_target(reward_command[:,1:3],away,distance)
            reward_command=reward_command.clone()
            scope=self._commanded(self.all_ids)
            mask=getattr(self,'joystick_mask',None)
            if self.config.get('safe_tracking_teleop_only') and mask is not None:
                scope=scope&mask           # route worlds follow a certified route; repulsion is for the joystick
            reward_command[:,1:3]=torch.where(scope[:,None],target,reward_command[:,1:3])
            self._safe_target=target
        gf_speed=None;crossed_value=None
        if self.operator_speed and self.operator_speed.get('gf_along'):
            gf_speed=self.op_speed.clamp_min(float(self.operator_speed['min']))
        if self.operator_speed and self.operator_speed.get('crossed_gate'):
            # V6: the head / hand / foot guidance terms pay a constant 4 per point past the goal line (x > 1.5 m in CAT
            # scenes, right at the gap exit) and ~0 in the open just before it: +16/s for being across sooner. Paid in
            # full only within the speed limit, like the goal bonus (V5).
            crossed_value=4.*(1.-self.op_over_ema/float(self.operator_speed['goal_compliance'])).clamp(0.,1.)
        rewards=self.math.native_rewards(gf_speed=gf_speed,crossed_value=crossed_value,facing_yaw=facing_yaw,stand_still='stand_still' in _get(self.config,'reward_config.scales',{}),
            stillness_speed=_get(self.config,'standing_requires_stillness_speed',None),heading_sdf=heading_sdf,heading_margins=heading_margins,standing_gf=float(_get(self.config,'standing_gf_bonus',4.)),sdf_knee=sdf_knee,action=action,last_action=i['last_act'],last_last_action=i['last_last_act'],
            joint_pos=d.qpos[:,7:],joint_vel=d.qvel[:,6:],last_joint_vel=i['last_joint_vel'],lower=self.lower,upper=self.upper,
            actuator_force=d.actuator_force,command=reward_command,pelvis_rpy=i['pelvis_rpy'],torso_rpy=i['torso_rpy'],
            head_z=i['positions'][:,0,2],torso_height=float(_get(self.config,'torso_height',[.5,1.])[1]),
            global_velocity=self._sensor('global_linvel_pelvis',self.all_ids),torso_angvel=i['torso_angvel'],navi=i['navi'],
            leg_rotations=d.xmat.reshape(self.num_envs,-1,3,3)[:,self.leg_ids],feet_pos=i['positions'][:,3:5],
            feet_sensor_velocity=torch.stack((self._sensor('left_foot_global_linvel',self.all_ids),self._sensor('right_foot_global_linvel',self.all_ids)),1),
            subtree_com=d.subtree_com[:,self.pelvis_body],feet_contact=contacts[:,:2],gait=i['gait'],foot_height=i['foot_height'],
            foot_height_stance=float(_get(self.config,'reward_config.foot_height_stance',0.)),gf=i['gf'],positions=i['positions'],velocities=i['velocities'],
            sdf=i['sdf'],crossed=self._crossed(i['positions'],self.all_ids),dt=self.dt,max_yaw=abs(float(_get(self.config,'ang_vel_yaw',[-.5,.5])[1])))
        hand_knee=self.config.get('hand_sdf_knee')
        hand_knees=None if hand_knee is None else action.new_full((self.num_envs,), hand_knee)
        if hand_knees is not None:
            rewards['handsdf']=tm.sdf_reward(i['sdf'][:,5:7],knee=hand_knees)
        if self.config.get('protected_hand_sdf_margin',False) and self.hand_contrast:
            rewards['handsdf']=tm.protected_hand_sdf_reward(i['sdf'][:,5:7],self.contrast,
                sdf_knee if hand_knees is None else hand_knees)
        balance=getattr(self,'balance_settings',None) is not None
        if balance:
            flat=self.bank.flat_balance[self.scene_ids]
            if self.reactive_objects is not None:flat=flat&~self.reactive_objects.state['active']
        protection_target=float(_get(self.config,'hand_protection_target_clearance',.04))
        protection_anticipation=float(_get(self.config,'hand_protection_anticipation_distance',.20))
        arm_margin=float(_get(self.config,'arm_clearance_margin',.08))
        tight=self.config.get('hand_clearance_tight')
        room_scale=None
        if tight:
            # Hand/elbow clearance targets shrink with the room the body has (pelvis distance to the blocking
            # footprint): 9 cm / 20 cm cannot be kept on both sides of a 0.34-0.44 m gap even sideways, so the
            # whole passage was one long penalty and standing in front of it cost nothing. Contact still ends
            # the episode; only the margin asked for shrinks.
            if tight.get('walls_only'):
                # Room to FULL-HEIGHT walls only (blocking at 0.25-0.95 m AND 1.0-1.4 m): side-gap walls relax the
                # hand margins, table tops (hand height, nothing above) and beams do not -- v8 relaxed them between
                # tables too and its hands touched a 0.60 m table gap in 4/4 field-driven course trials.
                if getattr(self,'_wall_map',None) is None:
                    from .blocking import BlockingMap
                    self._wall_map=BlockingMap(self.bank,also=(1.0,1.4))
                room,_=self._wall_map.sample(i['positions'][:,1:2,:2],self.scene_ids)
            else:
                room,_=self._blocking().sample(i['positions'][:,1:2,:2],self.scene_ids)
            room_scale=((room[:,0]-float(tight['low']))/(float(tight['high'])-float(tight['low']))).clamp(float(tight['floor']),1.)[:,None]
            if tight.get('cat_only'):
                # Rooms keep the rooms expert's full margins (it never had the relaxation) -- except, with
                # tight.passages, the room passages, where those margins cannot be kept (walls_only: between full-height
                # cabinets the margins relax, tabletops keep them).
                relaxed=self.bank.is_cat[self.scene_ids]|self.tight_passage_scene[self.scene_ids]
                room_scale=torch.where(relaxed[:,None],room_scale,torch.ones_like(room_scale))
            protection_target=protection_target*room_scale;protection_anticipation=protection_anticipation*room_scale
            arm_margin=arm_margin*room_scale
            # handsdf (cost below 5 cm) shrinks with the same room: sideways in a 0.34 m gap the hands are 6 cm
            # from the walls and handsdf alone cost ~-8.7 per step, as much as the whole positive reward.
            rewards['handsdf']=tm.sdf_reward(i['sdf'][:,5:7],knee=(.05 if hand_knee is None else hand_knee)*room_scale[:,0])
        far=self.config.get('reactive_hand_clearance')
        if far and self.reactive_objects is not None:
            # Standing episodes: get the hand well away from an approaching object (clearance-pressure target and
            # anticipation), not just out of contact. Traversal keeps its own tight-passage margins.
            s=self.reactive_objects.state;standing=s['active']&~s['walking']
            if self.config.get('reactive_far_threat_only'):standing=standing&(s['bucket']!=2)   # not for pass-by objects
            standing=standing[:,None]
            as_t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=self.device)
            protection_target=torch.where(standing,float(far['target']),as_t(protection_target))
            protection_anticipation=torch.where(standing,float(far['anticipation']),as_t(protection_anticipation))
        costs,telemetry=self.math.upper_stability_terms(i['motor_targets'][:,12:],i['previous_upper'],i['previous_previous_upper'],self.upper_home,
            i['sdf'][:,5:7],i['elbow_clearance'],dt=self.dt,velocity_scale=float(_get(self.config,'upper_velocity_cost_scale',2.)),
            acceleration_scale=float(_get(self.config,'upper_acceleration_cost_scale',20.)),posture_scale=float(_get(self.config,'upper_action_scale',.8)),
            hand_margin=float(_get(self.config,'hand_clearance_margin',.12)),elbow_margin=float(_get(self.config,'arm_clearance_margin',.08)),
            clearance_taper=float(_get(self.config,'upper_posture_clearance_taper',.12)),waist_weight=float(_get(self.config,'upper_cost_waist_weight',4.)),
            hand_protection=self.hand_protection,arm_velocity_weight=float(_get(self.config,'upper_arm_velocity_weight',.5)),
            arm_acceleration_weight=float(_get(self.config,'upper_arm_acceleration_weight',.1)),
            protection_target_clearance=protection_target,
            protection_anticipation_distance=protection_anticipation,
            protection_near_weight=float(_get(self.config,'hand_protection_near_weight',.8)),
            protection_posture_taper=float(_get(self.config,'hand_protection_posture_taper',.10)),
            contrast_arm_active=None)
        enabled=bool(_get(self.config,'hand_protection_enabled',True))
        rewards['wholebody_hand_clearance']=(telemetry['hand_clearance_pressure'] if self.hand_protection else
            (float(_get(self.config,'hand_clearance_margin',.12))-i['sdf'][:,5:7]).clamp_min(0).square().flatten(1).mean(-1))*enabled
        rewards['wholebody_arm_clearance']=(arm_margin-i['elbow_clearance']).clamp_min(0).square().mean(-1)*enabled
        if 'hip_deviation' in _get(self.config,'reward_config.scales',{}):
            # hip roll and yaw away from zero (both legs): toes out, crossed legs and crab steps look unnatural
            # (unitree_rl_gym hip_pos); squared, mean over the four joints
            hip=self.data.qpos[:,7:19][:,[1,2,7,8]]
            rewards['hip_deviation']=hip.square().mean(-1)
        if self.cadence:
            telemetry['gait_frequency_hz']=self.info['phase_dt']/(2*torch.pi*self.dt)
        if self.tracker is not None and self.track_info is not None:
            released=deadband=None
            if self.reflex:
                # The reflex rule: inside the band the field acts, not the reference (i['sdf'] is the clearance at the 13
                # body points after the hand radii, with thrown objects merged in).
                sdf_r=getattr(self,'_fp_sdf_true',None) if getattr(self,'fullpath',None) else None
                sdf_r=i['sdf'] if sdf_r is None else sdf_r
                hand_band=float(self.reflex.get('hand_band',.15))
                if hand_band > 0.:
                    released=sdf_r[:,5:7,0]<hand_band
                if getattr(self,'fullpath',None):
                    # S3 reflex: on a full plan an arm is released when its hand is closer than planned by more than tol
                    # (deviation) or closer than the hard floor; elsewhere the band rule stays
                    fp=self.fullpath;tol=float(fp.get('tol',.03));floor=float(fp.get('reflex_floor',.02))
                    hand=sdf_r[:,5:7,0];dev=(hand<self._fp_planned[:,5:7]-tol)|(hand<floor)
                    released=torch.where(self._fp_on[:,None],dev,released if released is not None else torch.zeros_like(dev))
                body=sdf_r[...,0].amin(-1)
                deadband=(float(self.reflex.get('body_band',.35))-body).clamp(0.,float(self.reflex.get('deadband',.20)))
            terms,tel=self.tracker.rewards(d.qpos[:,:2],self._root_yaw(self.all_ids),d.qpos[:,2],d.qpos[:,19:36],self.track_info,
                                           sigma=self.track_sigma,released=released,deadband=deadband)
            rewards.update(terms);telemetry.update(tel)
            if getattr(self,'fullpath',None):
                # foot tracking near hurdles (a high step within LEG_WINDOW m of the plan point): both feet sites vs plan
                _,feet_plan,leg=self.fullpath_feed.planned(self.all_ids)
                err=(i['positions'][:,3:5]-feet_plan).square().sum(-1).mean(-1)
                sig=float(self.fullpath.get('foot_sigma',.06))
                rewards['track_feet']=torch.exp(-err/sig**2)*leg*self._fp_on.float()
                telemetry.update(fp_worlds=(self.fullpath_feed.plan>=0).float(),fp_leg=leg*self._fp_on.float(),
                                 fp_foot_err_m=err.sqrt()*leg*self._fp_on.float())
            if self.online_planner is not None:
                plan=self.tracker.is_plan.float()
                telemetry.update(plan_clear_m=self.plan_clear*self.plan_fresh,plan_sideways=self.plan_side*self.plan_fresh,
                                 plan_replans=self.plan_fresh.clone(),plan_worlds=plan,plan_continued=self.plan_cont*self.plan_fresh)
        if room_scale is not None:
            telemetry['hand_room_scale']=room_scale[:,0]
        if getattr(self,'side_levels',None) is not None:
            telemetry['side_gap_stage']=torch.full_like(rewards['wholebody_arm_clearance'],float(self.side_stage))
        if getattr(self,'height_levels',None) is not None:
            telemetry['height_stage']=torch.full_like(rewards['wholebody_arm_clearance'],float(self.height_stage))
            telemetry['side_gap_sideways_start']=(self.side_placed&(self.side_levels[self.scene_ids]>=0)).float()
        if self.stabilization:rewards.update(costs)
        scales=_get(self.config,'reward_config.scales',{})
        if 'action_rate' in scales:rewards['action_rate']=self._action_rate
        if any(k in scales for k in ('stall','goal_progress','goal_bonus')):
            # Anti-refusal (reports/RL refusal versus attempt incentives.md): standing in front of an obstacle earned
            # the same ~15/step as crossing, so refusing was the reward-optimal answer. CAT-type (x-plane goal),
            # field-driven worlds only. stall: 1-s average forward speed < 0.1 m/s while > 0.5 m before the goal
            # plane and the goal not yet reached (ANYmal Parkour / Rudin 2022 'don't wait'); goal_progress: forward
            # speed toward the goal plane, capped at 0.6 m/s; goal_bonus: once, on the step the goal is reached.
            mask=getattr(self,'joystick_mask',None)
            cat=self.bank.crossed_is_plane[self.scene_ids]
            if self.config.get('table_progress_terms') and getattr(self,'table_scene',None) is not None:
                cat=cat|self.table_scene[self.scene_ids]     # table-edge passages also run start -> goal along +x (+-6 deg)
            if getattr(self,'passage_scene',None) is not None and bool(self.passage_scene.any()):
                cat=cat|self.passage_scene[self.scene_ids]   # hand-contrast / width-scaffold passages: also along +x (+-6 deg)
            cat=cat&(torch.ones_like(self.scene_ids,dtype=torch.bool) if mask is None else ~mask)
            vx=self._sensor('global_linvel_pelvis',self.all_ids)[:,0]
            i['progress_ema']=.98*i['progress_ema']+.02*vx
            reached=self.episode['goal_reached']
            ahead=self.bank.goals[self.scene_ids,0]-self.data.qpos[:,0]
            # passage_stall_factor: stopping in front of a room passage costs this many times the CAT stall weight.
            factor=float(self.config.get('passage_stall_factor',1.))
            stall_weight=torch.where(self.passage_scene[self.scene_ids],factor,1.) if factor!=1. else 1.
            if self.operator_speed:
                # Relative to the commanded speed: a slow pass earns full progress and is not a stall; a stop the
                # command asks for is not a stall either.
                s_=self.op_speed;go_=(i['command'][:,0]>.5)&(torch.linalg.vector_norm(i['command'][:,1:3],dim=-1)>1e-3)
                stalled_=i['progress_ema']<float(self.operator_speed['stall_fraction'])*s_
                progress_=torch.minimum(vx.clamp_min(0.),s_)/s_
            else:
                go_=torch.ones_like(cat);stalled_=i['progress_ema']<.1;progress_=vx.clamp(0.,.6)/.6
            gate=1.
            if self.operator_speed and self.operator_speed.get('goal_compliance'):
                # V5: the goal bonus is paid in full only for an arrival within the speed limit. Paid once at the goal
                # plane and discounted (0.98 per step), 2000 is worth ~730 one second out and ~35 four seconds out, and
                # every CAT / side-gap goal plane is 0.4-1.4 m past the obstacle: sprinting through the gap paid more
                # than any per-step cost could charge. Lost entirely after ~0.5 s above the limit within ~2 s.
                gate=(1.-self.op_over_ema/float(self.operator_speed['goal_compliance'])).clamp(0.,1.)
            terms=dict(stall=lambda:(cat&~reached&(ahead>.5)&stalled_&go_&(i['step']>25)).float()*stall_weight,
                       goal_progress=lambda:progress_*(cat&~reached),
                       goal_bonus=lambda:(cat&reached&~i['goal_prev']).float()*gate)
            for name,term in terms.items():
                if name in scales:rewards[name]=term()
            i['goal_prev']=reached.clone()
        if 'sideways_bonus' in scales and heading_sdf is not None:
            # Where a body facing the travel direction does not fit (heading gate closed), pay for being turned
            # sideways to it: |sin(facing - travel)|, 1 at 90 deg. Off in the open (gate 1).
            m_low,m_high=heading_margins
            gate=((heading_sdf.amin(-1)-m_low)/(m_high-m_low)).clamp(0.,1.)
            cmd=i['command'][:,1:3];moving=torch.linalg.vector_norm(cmd,dim=-1)>1e-6
            facing=torch.atan2(i['navi'][:,1,0],i['navi'][:,0,0])
            rewards['sideways_bonus']=(1.-gate)*torch.sin(facing-torch.atan2(cmd[:,1],cmd[:,0])).abs()*moving
            progress=self.config.get('sideways_bonus_progress')
            if progress:
                # Only while actually moving through: v9 learned to stand sideways in front of gaps and collect the
                # bonus (side-gap success 26% -> 16% while the bonus rose 0.30 -> 0.37 per step).
                travel=cmd/torch.linalg.vector_norm(cmd,dim=-1,keepdim=True).clamp_min(1e-6)
                along=(self._sensor('global_linvel_pelvis',self.all_ids)[:,:2]*travel).sum(-1)
                rewards['sideways_bonus']=rewards['sideways_bonus']*(along/float(progress)).clamp(0.,1.)
        if ('teleop_progress' in scales or 'teleop_stall' in scales) and getattr(self,'_safe_target',None) is not None:
            # Keyboard worlds: following a PASSABLE command must pay. Being upright and alive earns ~12.5 per step,
            # velocity tracking ~0.7, and any contact ends the episode -- so v3 learned to stop in front of
            # 10-20 cm hurdles (keyboard and even field-driven). The target is the blocking-footprint safe
            # velocity: walls and tables zero it (stopping there stays free), hurdles and beams do not.
            mask=getattr(self,'joystick_mask',None)
            target=self._safe_target;wanted=torch.linalg.vector_norm(target,dim=-1)
            active=(wanted>.15)&(torch.ones_like(wanted,dtype=torch.bool) if mask is None else mask)
            velocity=self._sensor('global_linvel_pelvis',self.all_ids)[:,:2]
            along=((velocity*target).sum(-1)/wanted.clamp_min(1e-6)).clamp_min(0.)
            if 'teleop_progress' in scales:
                rewards['teleop_progress']=(along/wanted.clamp_min(1e-6)).clamp_max(1.)*active
            if 'teleop_stall' in scales:
                rewards['teleop_stall']=((along<.05)&active).float()
        if self.config.get('heading_command') and getattr(self,'_heading_gate',None) is not None:
            # Face the reference heading where a body facing it fits; no demand (and no reward) in a
            # gap too narrow for it. Replaces the forward-facing bonus for route/joystick worlds.
            track=self._heading_gate*.5*(1.+torch.cos(self._heading_error))
            if 'heading_align' in rewards:
                rewards['heading_align']=torch.where(self._heading_commanded,track,rewards['heading_align'])
            telemetry['heading_gate']=torch.where(self._heading_commanded,self._heading_gate,torch.ones_like(track))
            telemetry['heading_error_abs']=(self._heading_error.abs()*self._heading_gate)*self._heading_commanded
        if self.config.get('yaw_command') and getattr(self,'joystick_yaw',None) is not None:
            mask=getattr(self,'joystick_mask',None)
            commanded=torch.ones(self.num_envs,dtype=torch.bool,device=self.device) if mask is None else mask
            if 'tracking_yaw' in scales:
                rate=self._sensor('global_angvel_pelvis',self.all_ids)[:,2]
                rewards['tracking_yaw']=self.math.yaw_tracking(self.joystick_yaw,rate)*commanded
            if 'heading_align' in rewards:   # joystick decides the facing: sideways/backward must not turn around
                rewards['heading_align']=rewards['heading_align']*~commanded
        if self.hand_body_region is not None:
            # Contact-only (penetration, no distance margin): tucking a hand close to the body is free.
            touching=contacts[:,self.hand_body_start:]
            if 'hand_body_contact' in scales:rewards['hand_body_contact']=touching.float().sum(-1)
            for k,region in enumerate(HAND_BODY_REGIONS):
                telemetry['hand_contact_'+region]=touching[:,self.hand_body_region==k].any(-1).float()
        if 'self_clearance' in scales:
            penalty,gap=tm.self_clearance_terms(i['positions'][:,5:7],self.hand_radii,d.xpos[:,self.capsule_a_ids],d.xpos[:,self.capsule_b_ids],
                self.capsule_radii,margin=float(_get(self.config,'self_clearance_margin',.04)))
            rewards['self_clearance']=penalty
            telemetry['self_clearance_min_m']=gap;telemetry['self_clearance_violation']=(gap<0).float()
        if 'spot_hold' in scales and self.reactive_objects is not None:
            # Positional: the cost of being AWAY from the standing spot, saturating at the 0.3 m
            # left-spot radius. stand_still prices speed; this prices the drift it accumulates.
            radius=float(_get(self.config,'reactive_spot_radius',.3))
            rewards['spot_hold']=(self.reactive_root_displacement/radius).clamp(0.,1.).square()
        power_all, lower_power=self.energy_meter.reward_power(d.ctrl,d.qvel[:,6:],self.dt)
        if getattr(self,'table_scene',None) is not None and bool(self.table_scene.any()):
            # Table-edge passages: pass forward and protect the hands with the arms (raise / tuck) instead of turning the
            # body sideways. table_facing prices facing away from the route direction while walking (0 forward, .5
            # sideways, 1 backward); table_leg_power prices leg + waist joint power, arms free, so moving the hands is
            # the cheap response. Both only in table-edge scenes; table_sideways is measured always.
            table=self.table_scene[self.scene_ids]
            cmd=i['command'][:,1:3];norm=torch.linalg.vector_norm(cmd,dim=-1)
            direction=cmd/norm.clamp_min(1e-6)[:,None]
            facing=torch.stack((facing_yaw.cos(),facing_yaw.sin()),-1)
            walking=table&(i['command'][:,0]>.5)&(norm>1e-6)
            alignment=(facing*direction).sum(-1)
            if 'table_facing' in scales:rewards['table_facing']=.5*(1.-alignment)*walking.float()
            if 'table_leg_power' in scales:
                rewards['table_leg_power']=lower_power*table.float()
            if 'table_power' in scales:rewards['table_power']=power_all*table.float()
            telemetry['table_power_w']=power_all*table.float()
            if 'table_hands_up' in scales:
                # Exploration guide for the forward pass between table pairs (0.44 m gap at the 0.70-0.72 m tabletops):
                # a hand within 0.30 m of a table earns credit for being above the tabletop band (palm z low -> high,
                # default 0.78 -> 0.86 m; the certified raised posture holds the palms at ~0.94 m).
                low,high=self.config.get('table_hands_up_band',(.78,.86))
                near=(i['sdf'][:,5:7,0]<.30).float()
                lift=((i['positions'][:,5:7,2]-low)/(high-low)).clamp(0.,1.)
                rewards['table_hands_up']=(near*lift).mean(-1)*table.float()
            # Protected table pairs (open pairs, ~1.5 m apart, are left free). The 0.44 m pairs leave the raised-hand
            # body ~4 cm per side. With the pelvis between the tables (+-0.10 m of a pair along the route), price the
            # cross-track distance from the route line beyond the slack a wider gap adds, (gap - 0.437) / 2, in units
            # of 5 cm, saturating at 10 cm; from 0.45 m before a pair (the hands are held ~0.43 m forward) to 0.15 m
            # after it, price the yaw error from the route tangent.
            # torch.where, not a mask product: scenes without a route (CAT) can carry non-finite route geometry.
            progress=self.navigation['progress_m'][:,None];spans=self.table_spans[self.scene_ids]
            near_pair=lambda before,after:((progress>=spans[...,0]-before)&(progress<=spans[...,1]+after)).any(-1)   # NaN -> False
            zone=table&near_pair(.10,.10)
            hand_zone=table&near_pair(.45,.15)
            slack=torch.nan_to_num(.5*(self.table_gap[self.scene_ids]-.437),nan=0.).clamp_min(0.)
            cross=torch.where(zone,self.navigation['cross_track'],0.)
            if 'table_center' in scales:
                rewards['table_center']=torch.where(zone,((cross-slack).clamp_min(0.)/.05).clamp(max=2.).square(),0.)
            if 'table_zone_facing' in scales:
                # Yaw error from the route tangent, (sin err / sin 10 deg)^2 saturating at 4 (20 deg; any backward
                # facing). 1 - cos is too flat here: 10-15 deg swings the forward-held hands 7-11 cm sideways and
                # widens the body ~1.5-2 cm per side, half of the clearance the 0.44 m pairs leave.
                tangent=self.navigation['tangent']/torch.linalg.vector_norm(self.navigation['tangent'],dim=-1,keepdim=True).clamp_min(1e-6)
                along=(facing*tangent).sum(-1);across=facing[:,0]*tangent[:,1]-facing[:,1]*tangent[:,0]
                error=torch.where(along>0,(across/.17365).square().clamp(max=4.),4.)
                rewards['table_zone_facing']=torch.where(hand_zone,error,0.)
            telemetry['table_walking']=walking.float();telemetry['table_sideways']=(walking&(alignment.abs()<.7071)).float()
            telemetry['table_zone']=zone.float();telemetry['table_cross_track_m']=cross
        if 'reactive_feet_hold' in scales and self.reactive_objects is not None:
            # Dense companion of the feet-planted rule: squared foot travel from the settled spot in units of feet_m,
            # while the rule is active (zero before settling). Slow foot creep otherwise meets its only signal at the
            # termination seconds later, and neither actor nor critic observes the distance from the spot.
            moved=(getattr(self,'_stationary_telemetry',None) or {}).get('reactive_feet_moved_m')
            if moved is not None:
                rule=getattr(self,'reactive_stationary',None) or SHADOW_STATIONARY
                rewards['reactive_feet_hold']=(moved/float(rule['feet_m'])).clamp(0.,1.).square()
        if self.reactive_objects is not None:
            s=self.reactive_objects.state;standing=(s['active']&~s['walking']).float()
            if self.config.get('standing_contact_control'):
                rewards['standing_alive']=standing
            if 'reactive_power' in scales:rewards['reactive_power']=power_all*standing
            telemetry['reactive_power_w']=power_all*standing;telemetry['reactive_standing']=standing
        # The global energy price applies outside standing reactive episodes and table scenes.
        priced=torch.ones_like(power_all,dtype=torch.bool)
        if getattr(self,'table_scene',None) is not None:priced&=~self.table_scene[self.scene_ids]
        if self.reactive_objects is not None:
            s=self.reactive_objects.state;priced&=~(s['active']&~s['walking'])
        if 'global_power' in scales:rewards['global_power']=power_all*priced.float()
        telemetry['energy_power_w']=power_all;telemetry['energy_priced_w']=power_all*priced.float()
        if 'route_energy' in scales:
            # Energy per metre (J1; docs/stationary_hands_20261113.md, "Energy per metre, not per second"), in place of
            # table_power + global_power. While the command says go, the price is P - q*v: joint power less the value
            # of progress, q joules per metre at v = pelvis speed along the commanded (world-frame) direction, capped
            # at the cruise speed. Minimising energy - q*distance minimises energy per metre when q is the policy's
            # own ratio (Dinkelbach 1967), so standing under a go command costs its full power while walking at that
            # ratio costs about nothing; a per-second price instead makes standing still the cheapest choice. While
            # the command says stop, the price is P alone. Standing episodes keep reactive_power. Table steps weigh
            # table_factor times more (E2: 0.02 at tables against 0.01 elsewhere), so the price per joule matches E4.
            spec=self.config['route_energy'];cmd=i['command'];c=cmd[:,1:3];norm=torch.linalg.vector_norm(c,dim=-1)
            go=((cmd[:,0]>.5)&(norm>.1)).float()
            v=(self._sensor('global_linvel_pelvis',self.all_ids)[:,:2]*c).sum(-1)/norm.clamp_min(1e-6)
            v=v.clamp(-float(spec['cap']),float(spec['cap']))*go
            routed=torch.ones_like(power_all)
            if self.reactive_objects is not None:
                s=self.reactive_objects.state;routed=(~(s['active']&~s['walking'])).float()
            weight=routed
            if getattr(self,'table_scene',None) is not None and float(spec.get('table_factor',1.))!=1.:
                weight=weight*torch.where(self.table_scene[self.scene_ids],float(spec['table_factor']),1.)
            baseline=float(spec.get('p0',0.))
            power=power_all+baseline if baseline else power_all
            rewards['route_energy']=(power-float(spec['q'])*v)*weight
            telemetry['energy_progress_mps']=v*routed;telemetry['energy_go']=go*routed
        if 'reactive_event' in scales and self.reactive_objects is not None:
            # Sparse, paid once per finished approach: +1 handled, -1 unhandled for a threatening
            # object (buckets 0/1), 0 for an unneeded flinch. Dense shaping (hand_clearance,
            # handsgf) carries the gradient; this makes the OUTCOME of an approach itself count.
            s=self.reactive_objects.state;finished=s['event_finished'].float()
            threatening=(s['event_bucket']!=2).float()
            rewards['reactive_event']=finished*(s['event_success'].float()-(1.-s['event_success'].float())*threatening)
        if any(k in scales for k in ('upright','stand_tall','torso_rate')):
            near=self.config.get('head_guidance_near_sdf')
            terms,crouch=tm.posture_terms(i['torso_rpy'][:,1],i['positions'][:,0,2],i['gf'][:,0],i['sdf'][:,0].reshape(-1),i['torso_angvel'],
                head_target=float(_get(self.config,'posture_head_target',1.20)),crouch_near=float(near) if near else None,
                torso_roll=i['torso_rpy'][:,0] if self.config.get('upright_roll') else None)
            gate=self.config.get('plan_crouch_gate')
            if gate is not None and self.tracker is not None and bool(self.tracker.is_plan.any()):
                # The plan says crouch (pelvis 0.3 s ahead below the gate height): standing tall and upright stop
                # paying, as they do when the head field points down. Measured on COMBO2 u500 in two beam courses:
                # 53-98% of the plans lowered the pelvis to 0.42-0.44 m, the robot never went below 0.77 m.
                t=self.tracker;z_ahead=t.plan_at(self.all_ids,t.plan_t+.3)[2]
                plan_crouch=t.is_plan&t.has_plan&t.valid&(z_ahead<float(gate))
                for k in ('upright','stand_tall'):
                    if k in terms:terms[k]=terms[k]*(~plan_crouch).float()
                crouch=crouch|plan_crouch;telemetry['plan_crouch']=plan_crouch.float()
            rewards.update({k:v for k,v in terms.items() if k in scales})
            telemetry['crouch_required']=crouch.float();telemetry['torso_pitch_abs']=i['torso_rpy'][:,1].abs()
        if self.hand_contrast:
            rotations=d.site_xmat.reshape(self.num_envs,-1,3,3)
            contrast,report=self.contrast_reward_terms(self.contrast,i['positions'][:,5:7],d.qpos[:,:2],
                rotations[:,self.pelvis_site,:,0],rotations[:,self.torso_site,:,0],
                region_scale=float(_get(self.config,'hand_contrast_region_scale',.15)),
                hand_good_distance=float(_get(self.config,'hand_contrast_metric_tolerance',.05)))
            if hasattr(self, 'tolerance_state'):
                _, loose = self.contrast_reward_terms(self.contrast,i['positions'][:,5:7],d.qpos[:,:2],
                    rotations[:,self.pelvis_site,:,0],rotations[:,self.torso_site,:,0],
                    region_scale=float(_get(self.config,'hand_contrast_region_scale',.15)),
                    hand_good_distance=self.tolerance_rungs[self.tolerance_episode_rung][:,None,None])
                report['hand_tolerance_good']=loose['hand_contrast_hand_good']
            from .lateral_corridor import lateral, corridor_cost, combined_pose, MARGIN, SCALE
            geometry = {k:v[self.scene_ids] for k,v in self.bank.acceptance.items()}
            y = lateral(i['positions'][:,5:7], geometry['origin'], geometry['tangent'])
            clearance = self.corridor_arms.clearance(d, geometry)
            telemetry['corridor_arm_clearance'] = clearance
            telemetry['corridor_good'] = combined_pose(y, geometry['bound'], report['hand_contrast_heading_good'], clearance)
            if self.config.get('lateral_corridor',False):
                active = geometry['protection']
                phase = self.contrast.get('reward_phase_weight',self.contrast['phase_weight'])*active
                rewards['wholebody_lateral_corridor'] = corridor_cost(y,geometry['bound'])*phase
                rewards['wholebody_corridor_arm'] = ((MARGIN-clearance).clamp_min(0)/SCALE).square()*phase
                contrast['wholebody_hand_contrast_region'] = torch.where(active,0.,contrast['wholebody_hand_contrast_region'])
            rewards.update({k:torch.zeros_like(v) for k,v in contrast.items()});telemetry.update(report)
        if balance:
            bonus,report=self.balance_terms(flat,i['positions'][:,5:7],d.qpos[:,:2],self.navigation['tangent'],
                self._sensor('global_linvel_pelvis',self.all_ids),self.balance_lower,self.balance_upper,**self.balance_reward)
            telemetry.update({'balance_'+key:value for key,value in report.items()})
        telemetry.update(getattr(self,'_stationary_telemetry',None) or {})
        self.telemetry=telemetry
        scales=_get(self.config,'reward_config.scales',{})
        missing=set(rewards)-set(scales)
        if missing:raise ValueError(f'Missing preserved reward scales: {sorted(missing)}')
        group=self.config.get('reward_group_scales')
        if self.operator_speed:
            # Same reward for a slow and a fast pass: clearance costs per metre (scaled by commanded / nominal speed, so
            # lingering still pays at the commanded rate) and velocity tracking relative to the commanded speed.
            nominal=float(self.operator_speed['nominal'])
            standing_=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
            if self.reactive_objects is not None:
                st_=self.reactive_objects.state;standing_=st_['active']&~st_['walking']
            op_=self.operator_speed;v_pelvis=self._sensor('global_linvel_pelvis',self.all_ids)[:,:2]
            if op_.get('smooth_tau'):
                # V3: tracking and overspeed read the mean velocity over ~smooth_tau, so the gait's sideways sway (a large
                # part of the pelvis velocity at 0.1 m/s) is not charged as tracking error or overspeed.
                a_=min(1.,self.dt/float(op_['smooth_tau']));self.op_vel_ema=(1-a_)*self.op_vel_ema+a_*v_pelvis
                v_mean=self.op_vel_ema
            else:
                v_mean=v_pelvis
            rate=self.op_speed
            if op_.get('clearance_per_metre'):
                # V4: at the larger of the commanded and the actual (0.4 s mean) speed. Scaled by the command alone, the
                # cost of a gap still fell with the time spent in it, so crossing faster than told paid (E2 / V3: told
                # 0.15 m/s, out of a 0.44 m gap at ~1 m/s); now a pass costs the same per metre at any speed above the
                # command, and lingering below it pays at the commanded rate.
                rate=torch.maximum(self.op_speed,torch.linalg.vector_norm(v_mean,dim=-1))
            factor=torch.where(standing_,1.,rate/nominal)
            for name in ('wholebody_hand_clearance','wholebody_arm_clearance','handsdf','feetdf','headdf','kneesdf','shldsdf'):
                if name in rewards:rewards[name]=rewards[name]*factor
            if 'tracking_root_field' in rewards:
                cmd_=reward_command[:,1:3];c_=torch.linalg.vector_norm(cmd_,dim=-1)
                scale_=torch.where(c_>1e-3,(nominal/c_.clamp_min(float(op_['min']))).square(),torch.ones_like(c_))
                rewards['tracking_root_field']=torch.exp(-4*(cmd_-v_mean).square().sum(-1)*scale_)
            telemetry['op_speed']=self.op_speed;telemetry['op_rest']=self.op_rest.float();telemetry['op_anchor_free']=self.anchor_free.float()
            v_xy=torch.linalg.vector_norm(v_pelvis,dim=-1)
            go_=(i['command'][:,0]>.5)&(torch.linalg.vector_norm(i['command'][:,1:3],dim=-1)>1e-3)&~standing_
            if op_.get('overspeed_inside'):
                # V3: mean speed above ratio x command + slack, relative to max(command, floor); inside the clip (below)
                allowed=float(op_['overspeed_ratio'])*torch.maximum(self.op_speed,self.op_speed_ema)+float(op_['overspeed_slack'])
                excess=((torch.linalg.vector_norm(v_mean,dim=-1)-allowed).clamp_min(0.)
                        /self.op_speed.clamp_min(float(op_['overspeed_floor']))*go_.float())
            else:
                allowed=1.2*torch.maximum(self.op_speed,self.op_speed_ema)
                excess=(v_xy-allowed).clamp_min(0.)/self.op_speed.clamp_min(float(op_['min']))*go_.float()
            if 'overspeed' in scales:rewards['overspeed']=excess
            if op_.get('goal_compliance'):
                over_=(go_&(torch.linalg.vector_norm(v_mean,dim=-1)>allowed)).float()
                self.op_over_ema=(1-self.dt/2.)*self.op_over_ema+self.dt/2.*over_
                telemetry['op_over_frac']=self.op_over_ema
            telemetry['op_speed_ratio']=torch.where(go_,v_xy/self.op_speed.clamp_min(1e-3),torch.zeros_like(v_xy))
            telemetry['op_mean_speed_ratio']=torch.where(go_,torch.linalg.vector_norm(v_mean,dim=-1)/self.op_speed.clamp_min(1e-3),
                                                         torch.zeros_like(v_xy))
        if group:
            # Per scene group (the teacher's own weights): 'room' overrides apply in room worlds, the global scales
            # in CAT worlds. One weight set for all scenes rebuilt the compromise the experts escaped (hand clearance
            # -60: narrow 53% -> ~30%).
            room_world=~self.bank.is_cat[self.scene_ids];over=group.get('room',{})
            unknown=set(over)-set(scales)
            if unknown:raise ValueError(f'reward_group_scales names unknown terms: {sorted(unknown)}')
            # Table-edge passages are room worlds, where the room group zeroes stall / goal_progress / goal_bonus: in front
            # of a narrow two-table gap, stopping cost nothing and squeezing through cost hand clearance, so the policy
            # stalled. With table_progress, those terms keep their CAT (global) weights in table-edge scenes.
            progress_terms=set(self.config.get('table_progress_terms') or ())
            table=getattr(self,'table_scene',None)
            if progress_terms and table is not None:
                passage=getattr(self,'passage_scene',None)
                exempt=table|passage if passage is not None else table   # passage_progress: room passages keep them too
                table_room=room_world&~exempt[self.scene_ids]
            else:
                table_room=room_world
            scaled={k:(v*torch.where(table_room if k in progress_terms else room_world,float(over[k]),float(scales[k])) if k in over
                       else v*float(scales[k])) for k,v in rewards.items()}
        else:
            scaled={k:v*float(scales[k]) for k,v in rewards.items()}
        if self.tracker is not None:
            # A random (non-field) reference leaves the guidance on purpose: stop paying for moving and facing along the
            # guidance there, or the policy is paid to ignore the reference. Distance and clearance terms stay.
            off=self.tracker.valid&(self.tracker.source!=self.track_field)
            for k in ('headgf','handsgf','feetgf','heading_align','sideways_bonus'):
                if k in scaled:scaled[k]=torch.where(off,torch.zeros_like(scaled[k]),scaled[k])
        if balance:scaled['flat_balance_posture_bonus']=bonus
        for name in ('wholebody_hand_contrast_region','wholebody_hand_contrast_heading','flat_balance_posture_bonus'):
            if name in scaled:scaled[name]=torch.zeros_like(scaled[name])
        if bool(self.stall_gate_scene.any()):
            # Stall gate (E4): in a room passage, while the route says go and the robot is not moving forward (the stall
            # test of the anti-refusal terms), no positive term is paid. Standing in front of a narrow cabinet passage had
            # earned ~+9 per step (upright, stand_tall, tracking_orientation, feetgf) while any touch inside ended the
            # episode, so fine-tuning learned never to enter (refused ~90%) although being inside paid more per step.
            # Costs stay, so stalling now earns about nothing -- no large negative that would make ending the episode
            # on purpose pay -- and entering (~+13 per step) wins even when a touch later ends it.
            cmd=i['command'];go=(cmd[:,0]>.5)&(torch.linalg.vector_norm(cmd[:,1:3],dim=-1)>.1)
            ahead=self.bank.goals[self.scene_ids,0]-self.data.qpos[:,0]
            stalled=(self.stall_gate_scene[self.scene_ids]&go&(i['progress_ema']<.1)&(ahead>.5)&(i['step']>25)
                     &~self.episode['goal_reached'])
            keep=(~stalled).float()
            scaled={k:torch.where(v>0,v*keep,v) for k,v in scaled.items()}
            self.telemetry['passage_stalled']=stalled.float()
        if self.refusal_training:
            from .refusal_training import apply_terms
            stalled = i['refusal_clock_s'] >= self.refusal_training['gate_s']
            apply_terms(scaled, self.refusal_passages[self.scene_ids] & self.track_info['route_moving'],
                        stalled, i['refusal_travel_m'], self.dt,
                        self.refusal_training['clearance_reference_speed_mps'])
        clearance=scaled['wholebody_hand_clearance']*self.dt
        if self.config.get('standing_contact_control') and 'reactive_power' in scaled:
            # Keep the price visible even at transitions where native reward clipping fires.
            clearance=clearance+scaled['reactive_power']*self.dt
        if 'overspeed' in scaled and not self.operator_speed.get('overspeed_inside'):
            # Outside the clip at 0 like hand clearance: one step of 2x overspeed must cost more than the ~0.8 a goal
            # bonus pays for arriving a step earlier, which a clipped term (at most the step's positive reward) cannot.
            # (V2; it made walking slowly pay less than standing, and ending the episode on purpose pay: V3 keeps it inside.)
            clearance=clearance+scaled['overspeed']*self.dt
        pre = sum(scaled.values())*self.dt-clearance
        from .reward_floor import hand_reward_floor
        reward, clipped, lift, slope = hand_reward_floor(
            pre, self.contrast, float(_get(self.config, 'hand_reward_soft_floor', 0.)))
        self.telemetry.update(reward_floor_clipped=clipped, reward_pre_floor_negative=pre < 0,
                              reward_soft_floor_lift=lift, reward_floor_slope=slope)
        return reward+clearance,scaled

    def _outcomes(self,done,truncation):
        self.info['minimum_episode_hand_clearance']=torch.minimum(self.info['minimum_episode_hand_clearance'],self.info['sdf'][:,5:7,0].amin(-1))
        failure=done&~truncation
        for key in ('fall','obstacle','self_contact','numerical','body_collision','hand_violation','elbow_violation','outside_bounds','route_lost')+(
                ('reactive_left_spot',) if getattr(self,'reactive_stationary',None) else ()):
            if key in self.episode:failure|=self.episode[key]
        successful=self.episode['goal_reached']&~failure
        resolved=~self.outcome_counted&(successful|failure|done)
        successful&=resolved
        leader=self.policy_ids==0
        navigation_leader=leader
        if getattr(self,'balance_settings',None) is not None:
            navigation_leader=leader&~self.bank.flat_balance[self.scene_ids]
        # Joystick episodes have no goal: they end by contact or by the clock, never by success. Counting
        # them halved every success rate (v8, 50% joystick: clutter 0.80 -> 0.41) and the per-scene
        # rates that drive adaptive scene sampling. They keep their own 'teleop' bucket metrics.
        teleop=getattr(self,'joystick_mask',None)
        if teleop is not None and self.config.get('teleop'):
            navigation_leader=navigation_leader&~teleop
        groups=self.bank.navigation_groups[self.scene_ids]
        for column,mask in enumerate((resolved,successful)):
            increments=torch.zeros(3,dtype=torch.long,device=self.device).scatter_add_(0,groups,(mask&navigation_leader).long())
            self.navigation_counts[:3,column]+=increments;self.navigation_counts[3,column]+=increments.sum()
        if getattr(self,'side_levels',None) is not None:
            levels=self.side_levels[self.scene_ids];current=(levels>=0)&(levels==self.side_stage)
            self.side_counts[0]+=int((resolved&current).sum());self.side_counts[1]+=int((successful&current).sum())
            sg=self.config['side_gap_curriculum']
            advance=(self.side_stage<self.side_levels.max()) and self.side_counts[0]>=int(sg['window']) and \
                self.side_counts[1]>=float(sg['advance'])*self.side_counts[0]
            if sg.get('tumbling') and self.side_counts[0]>=int(sg['window']) and not advance:
                self.side_counts=[0,0]      # judge each block of `window` episodes on its own: early failures do not linger
            if advance:
                self.side_stage+=1;self.side_counts=[0,0]
                self.probabilities=self.bank.probabilities(torch.ones_like(self.scene_success_ema)*(self.bank.weights>0)*
                    self._curriculum_mask(),stage=self.curriculum_stage)
        if getattr(self,'height_levels',None) is not None:
            levels=self.height_levels[self.scene_ids];current=(levels>=0)&(levels==self.height_stage)
            self.height_counts[0]+=int((resolved&current).sum());self.height_counts[1]+=int((successful&current).sum())
            hc=self.config['height_curriculum']
            advance=(self.height_stage<int(self.height_levels.max())) and self.height_counts[0]>=int(hc['window']) and \
                self.height_counts[1]>=float(hc['advance'])*self.height_counts[0]
            if self.height_counts[0]>=int(hc['window']) and not advance:
                self.height_counts=[0,0]    # judge each block of `window` episodes on its own
            if advance:
                self.height_stage+=1;self.height_counts=[0,0]
                self.probabilities=self.bank.probabilities(torch.ones_like(self.scene_success_ema)*(self.bank.weights>0)*
                    self._curriculum_mask(),stage=self.curriculum_stage)
        posture_success=successful
        if self.hand_contrast:
            c=self.contrast;t=self.telemetry
            zone=torch.arange(6,device=self.device)[None]==c['zone_index'][:,None]
            core=c['core_active'][:,None]&zone
            hand_good=t['hand_contrast_hand_good']>.5
            if self.config.get('lateral_corridor',False):
                hand_good=torch.where(c['role']==1,t['corridor_good'],hand_good)
            values=torch.stack((core,core&(t['hand_contrast_heading_good']>.5)[:,None],core&hand_good[:,None]),-1)
            self.zone_steps+=(values&(~self.outcome_counted)[:,None,None]).long()
            seen=self.zone_steps[:,:,0]>0
            heading=seen&(self.zone_steps[:,:,1]>=.9*self.zone_steps[:,:,0])
            hands=seen&(self.zone_steps[:,:,2]>=.9*self.zone_steps[:,:,0])
            requires_posture=(c['role']==1)|(c['role']==3)
            qualified=self.info['minimum_episode_hand_clearance']>=.04
            posture_success=successful&(~requires_posture|qualified)
            valid=(c['role']>=1)&(c['role']<=3);roles=(c['role']-1).clamp(0,2).long()
            for column,mask in enumerate((resolved&valid&leader,posture_success&valid&leader)):
                self.contrast_counts[:,column]+=torch.zeros(3,dtype=torch.long,device=self.device).scatter_add_(0,roles,mask.long())
            for column,mask in enumerate((resolved&leader,posture_success&leader)):
                # `enabled` means inside a zone NOW; goals lie beyond zones.
                # Scene role remains valid throughout the whole episode.
                valid_role=c['role']>=0
                self.role_counts[:,column]+=torch.zeros(4,dtype=torch.long,device=self.device).scatter_add_(0,c['role'].clamp_min(0).long(),(mask&valid_role).long())
        curriculum_success=posture_success
        if hasattr(self, 'tolerance_state'):
            from .tolerance_curriculum import advance
            self.tolerance_zone_steps+=(core & (t['hand_tolerance_good']>.5)[:,None]
                & (~self.outcome_counted)[:,None]).long()
            loose_hands=seen & (self.tolerance_zone_steps>=.9*self.zone_steps[:,:,0])
            loose_qualified=(~c['required_forward_zones']|heading).all(-1)&(~c['required_hand_zones']|loose_hands).all(-1)
            curriculum_success=successful & (~requires_posture|loose_qualified)
            advance(self.tolerance_state,self.config['hand_tolerance_curriculum'],roles=c['role'],
                episode_rungs=self.tolerance_episode_rung,
                eligible=resolved & leader & ~self.info.get('hand_raised_seeded',torch.zeros_like(resolved)),
                success=curriculum_success)
        if hasattr(self, 'speed_state'):
            from .speed_curriculum import observe
            observe(self.speed_state,self.config['hand_speed_curriculum'],context=c,
                previous_progress=self.speed_state['previous_progress'],progress=self.navigation['progress_m'],
                strict_good=t['hand_contrast_hand_good']>.5,heading_good=t['hand_contrast_heading_good']>.5,
                failure=failure,resolved=resolved,leader=leader,
                seeded=self.info.get('hand_raised_seeded',torch.zeros_like(resolved)),dt=self.dt)
        self.outcome_counted|=resolved
        # Original survival-based adaptation remains for old scenes. Only hand
        # tasks use clean arrival. Protected/transition scenes additionally
        # require minimum hand clearance; box compliance is diagnostic only.
        contrast_scene=(self.bank.roles[self.scene_ids]>=0) if self.bank.roles is not None else torch.zeros_like(done)
        adapted_done=torch.where(contrast_scene,resolved,done)
        if teleop is not None and self.config.get('teleop'):
            adapted_done=adapted_done&~teleop       # sampling statistics: route episodes only
        adapted_success=torch.where(contrast_scene,curriculum_success,truncation)
        width=getattr(self.bank,'width_curriculum',None)
        if width is not None:
            levels=self.bank.width_levels[self.scene_ids]
            eligible=(self.bank.roles[self.scene_ids]==2)&leader&resolved
            self.curriculum_completed.scatter_add_(0,levels.clamp_min(0),(eligible).long())
            self.curriculum_goals.scatter_add_(0,levels.clamp_min(0),(eligible&successful).long())
            stage=self.curriculum_stage
            rate=self.curriculum_goals[stage]/self.curriculum_completed[stage].clamp_min(1)
            self.curriculum_stage=stage+((stage<len(width['rung_widths_m'])-1)&
                (self.curriculum_completed[stage]>=width['min_completed'])&(rate>=width['success_threshold'])).long()
        if self.bank.levels is not None:
            levels=self.bank.levels[self.scene_ids];hand=levels>=0
            clean=self.episode['goal_reached']&~failure
            adapted_success=torch.where(hand,clean,truncation)
            indices=levels.clamp_min(0)
            self.curriculum_completed.scatter_add_(0,indices,(hand&resolved).long())
            self.curriculum_goals.scatter_add_(0,indices,(hand&successful).long())
            stage=self.curriculum_stage
            rate=self.curriculum_goals[stage]/self.curriculum_completed[stage].clamp_min(1)
            threshold=hand_curriculum_threshold(self.config, getattr(self.bank, 'manifest', None))
            self.curriculum_stage=stage+((stage<2)&(self.curriculum_completed[stage]>=64)&(rate>=threshold)).long()
        counts=torch.zeros_like(self.scene_episode_ema).scatter_add_(0,self.scene_ids,adapted_done.float())
        goals=torch.zeros_like(self.scene_success_ema).scatter_add_(0,self.scene_ids,(adapted_done&adapted_success).float())
        decay=float(_get(self.config,'pf_config.sampling_ema_decay',.95));alpha=float(_get(self.config,'pf_config.sampling_alpha',1.))
        self.scene_episode_ema=decay*self.scene_episode_ema+counts;self.scene_success_ema=decay*self.scene_success_ema+goals
        rates=self.scene_success_ema/(self.scene_episode_ema+1e-6)
        weights=((1-rates)**alpha).clamp_min(1e-3)*(self.bank.weights>0)
        weights=weights*self._curriculum_mask()
        self.probabilities=self.bank.probabilities(weights,stage=self.curriculum_stage)
        return resolved,successful

    def _zone_progress_counts(self):
        """Visited core zones / valid passage zones, including unshaped narrow zones."""
        valid = self.bank.contrast['zone_valid'][self.scene_ids]
        valid = valid & self.bank.contrast['enabled'][self.scene_ids, None]
        return ((self.zone_steps[:, :, 0] > 0) & valid).sum(-1), valid.sum(-1)

    @torch.no_grad()
    def step(self,action,*,position_targets=None):
        if action.shape!=(self.num_envs,29):raise ValueError('Expected [num_envs,29] actions')
        ids=self.all_ids;i=self.info;d=self.data
        if self.refusal_training:
            previous_xy = d.qpos[:, :2].clone()
        style_now=self._style_features() if getattr(self,'style_prior',None) is not None else None
        if self.config.get('teleop') and getattr(self,'joystick_mask',None) is not None:
            self._teleop_resample()
        if getattr(self,'joystick_body',None) is not None:
            self._joystick_body_to_world()
        theta=self._rand((self.num_envs,),0.,2*torch.pi)
        magnitude=self._rand((self.num_envs,),*_get(self.config,'push_config.magnitude_range',[.1,1.]))
        signal=((i['push_step']+1)%i['push_interval']==0)&bool(_get(self.config,'push_config.enable',True))
        self._push_signal=signal
        push=torch.stack((theta.cos(),theta.sin()),-1)*(signal*magnitude)[:,None]
        d.qvel[:,:2]+=push
        if position_targets is None:
            targets=self.math.motor_targets(action,i['motor_targets'],self.nominal,self.lower,self.upper,
                action_scale=float(_get(self.config,'action_scale',.5)),upper_action_scale=self.upper_action_scales,
                upper_target_rate=float(_get(self.config,'upper_target_rate',2.)),dt=self.dt)
        else:
            if position_targets.shape != action.shape:
                raise ValueError('Expected [num_envs,29] external PD targets')
            targets = position_targets
        regions=torch.zeros((self.num_envs,6),dtype=torch.bool,device=self.device)
        robot_initiated=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device) if self.reactive_objects is not None else None
        object_initiated=robot_initiated.clone() if robot_initiated is not None else None
        if self.reactive_objects is not None:
            self.reactive_objects.begin_step(self.info['velocities'][:,5:7])
        self.energy_meter.begin_step()
        event_energy=getattr(self.reactive_objects,'energy_observer',None)
        for substep in range(self.n_substeps):
            if self.reactive_objects is not None:
                reactive_before=self.reactive_objects.advance(self.sim.final_collision_data(),self.dt/self.n_substeps)
            feedforward=None
            if self.upper_gravity is not None:
                # Derived poses after mj_step are pre-integration; refresh kinematics.
                current=self.sim.final_collision_data()
                feedforward=torch.zeros_like(d.ctrl)
                feedforward[:,12:]=self.upper_gravity(current)
            applied=targets
            if getattr(self,'robust',None) or self.upper_average:
                # Observation-to-motor latency of `latency_substeps` physics substeps (up to two control periods): the
                # motors track the newest targets issued at least that long ago (`older`: the one issued before it).
                if getattr(self,'robust',None):
                    lat=i['latency_substeps'][:,None]
                    fresh,mid=substep>=lat,substep+self.n_substeps>=lat
                    applied=torch.where(fresh,targets,torch.where(mid,i['motor_targets'],i['motor_targets_prev']))
                    older=torch.where(fresh,i['motor_targets'],torch.where(mid,i['motor_targets_prev'],i['motor_targets_prev2']))
                else:
                    older=i['motor_targets']
                if self.upper_average:
                    applied=torch.cat((applied[:,:12],.5*(applied[:,12:]+older[:,12:])),-1)
            offset=i['torque_offset'] if getattr(self,'robust',None) else None
            policy_torque,torque=self.math.pd_torques(d.qpos[:,7:],d.qvel[:,6:],applied,self.kps,self.kds,i['kp'],i['kd'],
                i['rfi'],self._rand((self.num_envs,29),-1.,1.),self.torque_limit,feedforward=feedforward,torque_offset=offset)
            sample=self.energy_meter.record(policy_torque,torque,d.qvel[:,6:],self.sim_dt)
            if event_energy is not None:event_energy.record(sample)
            d.ctrl.copy_(torque)
            self.sim.step()
            if self.reactive_objects is not None:
                dynamic_regions,robot_hit=self.reactive_objects.contacts(self.sim.final_collision_data(),*reactive_before)
                regions|=dynamic_regions;robot_initiated|=robot_hit
                object_initiated|=self.reactive_objects.last_object_contacts
            # Interactive demo (sim_cpu) checks obstacle contact once per control step: per substep it
            # is 80% of a single-world CPU step. Training keeps the per-substep check.
            if self.collision is not None and getattr(self,'collision_every_substep',True):regions|=self.collision(self.scene_ids,d)
        if self.collision is not None:regions|=self.collision(self.scene_ids,self.sim.final_collision_data())
        contacts=self.sim.contact_flags(self.contact_pairs)
        if getattr(self,'robust',None) or self.upper_average:
            i['motor_targets_prev2']=i['motor_targets_prev'];i['motor_targets_prev']=i['motor_targets']
        i['motor_targets']=targets
        rotations=d.site_xmat.reshape(self.num_envs,-1,3,3)
        pelvis,torso=rotations[:,self.pelvis_site],rotations[:,self.torso_site]
        navi=self.math.navi_rotation(pelvis);i['navi']=navi
        i['pelvis_rpy']=self.math.matrix_rpy(navi.transpose(-1,-2)@pelvis)
        i['torso_rpy']=self.math.matrix_rpy(navi.transpose(-1,-2)@torso)
        i['torso_angvel']=torch.einsum('bij,bj->bi',navi.transpose(-1,-2)@torso,self._sensor('gyro_torso',ids))
        i['last_command']=i['command'].clone()
        positions=self._poses(ids);velocities=(positions-i['positions'])/self.dt
        # The original stores finite-difference velocities only for head/feet/hands.
        velocities[:,[1,2,7,8,9,10]]=0.
        self._navigation(ids)
        if self.operator_speed:self._operator_speed_step()
        if self.tracker is not None:
            # Tracker v1: advance the reference clock (it waits for a lagging robot) and re-anchor lost references.
            self.track_info=self.tracker.step(d.qpos[:,:2],self.dt,sample_dir=self._track_dir,op_speed=self.op_speed)
            lost=torch.nonzero(self.tracker.lost,as_tuple=False)[:,0]
            if len(lost):self.tracker.reanchor(lost,d.qpos[lost,:2],self._root_yaw(lost),sample_dir=self._track_dir,op_speed=self.op_speed[lost])
            if getattr(self,'fullpath_feed',None) is not None:
                # full-path worlds: the robot's match on its plan every step, then the reference clock
                self.fullpath_feed.match(self.all_ids,d.qpos[:,:2]);self.fullpath_feed.advance(self.all_ids,self.tracker.route_speed)
            if self.online_planner is not None:
                self.plan_fresh.zero_();self._replan(self.tracker.due())
        gf,bf,sdf,command=self._fields(positions,d.qpos[:,:2],ids,store=True)
        if getattr(self,'robust',None):
            self._robust_steps+=1
            update=i['step']%i['pose_period']==0
            estimate,error=self._pose_estimate(d.qpos[:,:7],ids)
            odom=torch.where(update[:,None],estimate,i['odom_delay'])
            i['pose_error']=torch.where(update[:,None],error,i['pose_error'])
            rot=self.math.quat_rotate(i['pose_error'][:,None].expand(-1,3,-1),pelvis.transpose(-1,-2)).transpose(-1,-2)
            i['navi_actor']=self.math.navi_rotation(rot)
        else:
            update=i['step']%5==0
            odom=torch.where(update[:,None],d.qpos[:,:7],i['odom_delay'])
        delayed=self.math.delay_body_pos(d.qpos,odom,positions)
        gfd,bfd,sdfd,command_delay=self._fields(delayed,odom[:,:2],ids)
        if self.tracker is not None:
            command,command_delay=self._track_command(command,command_delay,d.qpos[:,:2],odom[:,:2])
        # Standing sets both foot phases to 0; walking resumed from there commanded a synchronized
        # hop (gait [1,1]/[-1,-1]) and the policy stayed in place: measured on the flat scene, a
        # 0.5 m/s command after a 2 s stand gave ~0.01 m/s. Restore anti-phase stepping on every
        # route/joystick restart, not only inside the old speed curriculum.
        from .speed_curriculum import restart_phase
        eligible=self._commanded(ids)
        if hasattr(self, 'speed_state'):
            eligible=eligible|(self.contrast['role']==1)|(self.contrast['role']==3)
        restart=self._commanded(ids)
        if self.operator_speed:
            # No permanent stop latch: a stop lasts while the command is zero and walking resumes when it returns
            # (the robot executor re-arms on new fields).
            restart=torch.ones_like(restart);eligible=torch.ones_like(eligible)
        phase_input=restart_phase(i['phase'],i['last_command'],command,eligible)
        if self.cadence:
            # stride frequency from the commanded speed (|v| of the command actually given, plan or field), ramped in
            # from the episode's old fixed frequency, low-passed so the phase rate never jumps
            c=self.cadence;self._cadence_steps+=1
            speed=torch.linalg.vector_norm(command[:,1:3],dim=-1)
            target=(float(c['a'])+float(c['b'])*speed).clamp(float(c['lo']),float(c['hi']))*i['cadence_noise']
            alpha=min(1.,self._cadence_steps/max(float(c['ramp_steps']),1.))
            target=alpha*target+(1.-alpha)*i['base_freq']
            i['phase_dt']=i['phase_dt']+(2*torch.pi*self.dt*target-i['phase_dt'])*min(1.,self.dt/float(c['tau']))
        command,stop,phase,gait=self.math.update_phase(command,i['last_command'],i['stop_timestep'],phase_input,i['phase_dt'],
            float(_get(self.config,'gait_config.gait_bound',.6)),restart)
        if hasattr(self, 'speed_state'):
            from .speed_curriculum import speed_limit, standing_phase
            _,_,hold=speed_limit(self.speed_state,self.contrast,ids,self.dt)
            command,command_delay,stop,phase,gait=standing_phase(command,command_delay,stop,phase,gait,hold)
        if self.reactive_objects is not None:
            # update_phase rewrites move=1 at zero speed, so standing-object episodes were being
            # commanded to walk at zero velocity (and the standing bonus never paid). Force a
            # real stance for them; the walking variant keeps its route command.
            from .speed_curriculum import standing_phase as _stance
            standing=self.reactive_objects.state['active'][ids]&~self.reactive_objects.state['walking'][ids]
            command,command_delay,stop,phase,gait=_stance(command,command_delay,stop,phase,gait,standing)
        move=(command[:,0]>.5)[:,None,None]
        normalize=lambda field:field/(torch.linalg.vector_norm(field,dim=-1,keepdim=True)+1e-6)
        normalized_gfd,normalized_bfd=normalize(gfd)*move,normalize(bfd)
        # CAT computes the true command before normalizing fields, but computes
        # the delayed command AFTER normalization and the current move gate.
        # Room guidance is an explicit override independent of this projection.
        native_delayed=self.math.compute_cmd_from_rtf(normalized_gfd[:,1],normalized_gfd[:,[0,3,4,5,6]],normalized_bfd[:,[0,3,4,5,6]])
        if self.operator_speed:native_delayed=self._operator_command(normalized_gfd,normalized_bfd,ids)
        command_delay=torch.where(self._commanded(ids)[:,None],command_delay,native_delayed)
        i.update(gf=normalize(gf)*move,bf=normalize(bf),sdf=sdf,gf_delay=normalized_gfd,bf_delay=normalized_bfd,sdf_delay=sdfd,
                 command=command,command_delay=command_delay,odom_delay=odom,stop_timestep=stop,phase=phase,gait=gait,
                 positions=positions,velocities=velocities)
        i['push_step']+=1;i['step']+=1
        if 'action_rate' in _get(self.config,'reward_config.scales',{}):
            # First and second differences of the policy action. The legacy smoothness_action term
            # reads last_act AFTER it is overwritten below, so its rate parts are (0, first difference).
            self._action_rate=((action-i['last_act']).square()+(action-2*i['last_act']+i['last_last_act']).square()).sum(-1)
        i['last_last_act']=i['last_act'].clone();i['last_act']=action.clone()
        self._observe(ids,contacts[:,:2])
        terminated,faults=self._termination(regions,contacts)
        if self.refusal_training:
            from .refusal_training import advance_clock
            moving_route = (self.track_info['route_moving'] & ~self.episode['goal_reached']
                            & ~self.episode['obstacle'] & (i['step'] > 50))
            i['refusal_progress_m'], i['refusal_clock_s'] = advance_clock(
                i['refusal_progress_m'], i['refusal_clock_s'], moving_route,
                self.track_info['route_advance'], self.dt, self.refusal_training['progress_m'])
            i['refusal_travel_m'] = torch.linalg.vector_norm(d.qpos[:, :2] - previous_xy, dim=-1)
        reward,components=self._rewards(action,contacts)
        penalty=-float(_get(self.config,'wholebody.body_collision.event_penalty',1.))*regions.any(-1)
        if getattr(self,'_soft_contact',None) is not None:
            weight=self.config['contact_penalty'] if self.config.get('contact_penalty') is not None else self.config['passage_soft_contact']
            penalty=penalty-float(weight)*self._soft_contact
        if self.collision is not None:reward+=penalty;components['body_collision_event']=penalty
        i['wrapper_steps']+=1
        lengths=self.bank.episode_lengths[self.scene_ids]
        if self.operator_speed:lengths=(lengths.float()*self.op_length_scale).long()   # slow episodes get the time they need
        if self.reactive_objects is not None:
            lengths=torch.where(self.reactive_objects.state['active'],int(self.reactive_objects.episode_length),lengths)
        if self.config.get('teleop') and getattr(self,'joystick_mask',None) is not None:
            lengths=torch.where(self.joystick_mask,int(round(float(self.config['teleop']['episode_seconds'])/self.dt)),lengths)
        timeout=i['wrapper_steps']>=lengths
        if self.config.get('eval_goal_stop'):
            timeout = timeout | self.episode['goal_reached']
        hold=self.config.get('goal_hold_seconds')
        if hold:
            # Reaching the goal never ended a room episode: a robot that arrived at step 500 stood
            # parked there until the 4000-step horizon, so ~2/3 of room experience was standing at
            # goals and fresh navigation attempts starved. End it after a short stand instead. This is
            # a TRUNCATION (value bootstrapped), not a terminal state, so arriving early is not taxed
            # by losing the future standing reward.
            i['goal_steps']=torch.where(self.episode['goal_reached']&self.navigation['enabled'],i['goal_steps']+1,0)
            timeout=timeout|(i['goal_steps']*self.dt>=float(hold))
        ground=self.config.get('goal_ground')
        if ground:
            # CAT-type episodes also end after a short stand at the goal (before: they ran to the 20 s limit past the line).
            if 'ground_goal_steps' not in i:
                i['ground_goal_steps']=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
            plane_=self.bank.crossed_is_plane[self.scene_ids]
            i['ground_goal_steps']=torch.where(self.episode['goal_reached']&plane_,i['ground_goal_steps']+1,0)
            timeout=timeout|(i['ground_goal_steps']*self.dt>=float(ground['hold_seconds']))
        if self.refusal_training:
            from .refusal_training import refusal_failure
            failed = refusal_failure(moving_route, i['refusal_clock_s'], timeout, terminated,
                                     self.episode['obstacle'], self.episode['fall'], self.episode['goal_reached'],
                                     self.refusal_training['timeout_s'])
            refusal_cost = -self.refusal_timeout_cost * failed.float()
            reward += refusal_cost
            components['refusal_timeout_event'] = refusal_cost
            terminated = terminated | failed
        if self.config.get('timeout_failure'):
            # A CAT-type episode that runs out of time without reaching the goal is a FAILURE (terminal, no bootstrap):
            # the task is "cross within the time limit" (Pardo et al. 2018). Bootstrapping it valued refusing as if the
            # robot could stand there forever. Only full-length episodes (not the shortened ones at launch), only
            # field-driven worlds; reached-goal timeouts stay truncations.
            mask=getattr(self,'joystick_mask',None)
            field=torch.ones_like(timeout) if mask is None else ~mask
            failed=timeout&~terminated&self.bank.crossed_is_plane[self.scene_ids]&field&~self.episode['goal_reached']&(i['step']>=(.9*lengths).long())
            terminated=terminated|failed
        truncated=timeout&~terminated;done=terminated|timeout
        resolved,successful=self._outcomes(done,truncated)
        self.episode_reward+=reward
        terminal_obs={k:v.clone() for k,v in self.obs.items()}
        metrics={'reward/'+k:v for k,v in components.items()}
        i['energy_j'].add_(self.energy_meter.step_j)
        i['energy_steps'].add_(1)
        metrics['energy/step_w']=self.energy_meter.step_j/self.dt
        metrics['energy/episode_j']=i['energy_j'].clone()
        metrics['energy/episode_steps']=i['energy_steps'].clone()
        if event_energy is not None:
            if self.reactive_objects is not None:
                s=self.reactive_objects.state
                failed=done & (faults.get('fall',torch.zeros_like(done)) | regions.any(-1))
                event_energy.abort(failed,s['bucket'],s['target_hand'])
            event_energy.reset(done)
        metrics.update(navigation_counts=self.navigation_counts.clone(),contrast_counts=self.contrast_counts.clone(),role_counts=self.role_counts.clone(),
            episode_return=self.episode_reward.clone(),episode_length=i['step'].clone(),resolved=resolved,successful=successful,
            scene_ids=self.scene_ids.clone(),collision_regions=regions,
            # True once this episode has reached a verdict. At `done`, still False means the
            # episode ended having decided nothing -- the honest failure mode that
            # successes/resolved silently drops from its denominator.
            outcome_counted=self.outcome_counted.clone())
        if getattr(self,'joystick_mask',None) is not None:metrics['teleop/active']=self.joystick_mask.clone()
        if self.reactive_objects is not None:
            metrics.update({'reactive/active':self.reactive_objects.state['active'].clone(),
                # The distance the scene AUTHORED the object to stop at. Achieved gap minus
                # this is the only unambiguous read on priority #1: a policy that does nothing
                # sits at 0, one that retreats goes positive, one that reaches in goes negative.
                # The raw "hand within 0.20 m" fraction cannot distinguish successful avoidance
                # from an object that never arrived, which is exactly how the inert-task bug hid.
                'reactive/target_clearance':self.reactive_objects.state['clearance'].amin(-1).clone(),
                'reactive/scene':self.reactive_objects.state['scene'].clone(),
                'reactive/robot_initiated_contact':robot_initiated,
                'reactive/object_initiated_contact':object_initiated,
                'reactive/root_displacement_m':self.reactive_root_displacement.clone(),
                'reactive/walking':self.reactive_objects.state['walking'].clone(),
                'reactive/root_speed_m_s':torch.linalg.vector_norm(self._sensor('global_linvel_pelvis',self.all_ids)[:,:2],dim=-1),
                'reactive/yaw_rate_rad_s':self.info['torso_angvel'][:,2].abs(),
                'reactive/event_finished':self.reactive_objects.state['event_finished'].clone(),
                'reactive/event_success':self.reactive_objects.state['event_success'].clone(),
                'reactive/event_bucket':self.reactive_objects.state['event_bucket'].clone(),
                'reactive/event_retreat_m':self.reactive_objects.state['event_retreat'].clone()})
        metrics['acceptance/hand_clearance']=i['sdf'][:,5:7,0].clone()
        metrics['acceptance/root_xy']=d.qpos[:,:2].clone()
        if getattr(self, 'measure_track_progress', False):
            metrics['track_route_advance_m'] = self.track_info['route_advance'].clone()
            metrics['track_route_moving'] = self.track_info['route_moving'].clone()
        from .response_split import initial, advance, PREFIX
        if PREFIX+'active' not in i:  # Legacy checkpoint.
            i.update({PREFIX+k:v for k,v in initial(d.qpos[:,:3]).items()})
        response_state = {k:i[PREFIX+k] for k in ('active','hand','root','relative','normal')}
        response = advance(response_state, i['positions'][:,5:7], d.qpos[:,:3],
                           i['sdf'][:,5:7,0], i['bf'][:,5:7], done | resolved)
        i.update({PREFIX+k:v for k,v in response_state.items()})
        metrics.update({'response_split/'+k:v for k,v in response.items()})
        metrics['response_split/active_count'] = response_state['active'].float().clone()
        if self.hand_contrast:
            metrics['acceptance/protection_good']=self.telemetry['corridor_good'].clone()
            metrics['corridor_pose_good']=self.telemetry['corridor_good'].float().clone()
            if self.config.get('lateral_corridor',False):
                speed=(self._sensor('global_linvel_pelvis',self.all_ids)[:,:2]*self.navigation['tangent']).sum(-1)
                metrics['corridor_selection_good']=(self.telemetry['corridor_good'] & (speed>=.2)).float()
            metrics['corridor_arm_clearance']=self.telemetry['corridor_arm_clearance'].clone()
            # Capture physical transition telemetry before autoreset clears zones.
            if self.raised_reset_fraction:
                metrics['hand_raised_seeded']=i['hand_raised_seeded'].clone()
            if hasattr(self.bank, 'hand_scene_kind'):
                metrics['hand_scene_kind']=self.bank.hand_scene_kind[self.scene_ids]
            metrics['protected_core'] = (self.contrast['role']==1)&self.contrast['core_active']
            metrics['reward_floor_clipped'] = self.telemetry['reward_floor_clipped'].clone()
            for key in ('reward_pre_floor_negative', 'reward_soft_floor_lift', 'reward_floor_slope'):
                metrics[key] = self.telemetry[key].clone()
            for key in ('self_clearance_min_m', 'self_clearance_violation', 'crouch_required', 'torso_pitch_abs',
                        'hand_contact_trunk', 'hand_contact_head', 'hand_contact_arm', 'hand_contact_hand',
                        'heading_gate', 'heading_error_abs', 'hand_room_scale', 'side_gap_stage', 'height_stage', 'gait_frequency_hz', 'plan_crouch', 'side_gap_sideways_start',
                        'reactive_power_w', 'reactive_standing', 'reactive_end_lift', 'reactive_end_slide', 'reactive_end_drift',
                        'reactive_violation', 'reactive_settled', 'reactive_feet_moved_m', 'table_walking', 'table_sideways',
                        'table_zone', 'table_cross_track_m', 'table_power_w', 'energy_power_w', 'energy_priced_w', 'passage_stalled',
                        'energy_progress_mps', 'energy_go', 'op_speed', 'op_rest', 'op_anchor_free', 'op_speed_ratio',
                        'op_mean_speed_ratio', 'op_over_frac', 'track_error_m', 'track_valid', 'track_lost', 'track_plan',
                        'track_released', 'track_fallback', 'plan_clear_m', 'plan_sideways', 'plan_replans', 'plan_worlds',
                        'plan_continued'):
                if key in self.telemetry: metrics[key] = self.telemetry[key].clone()
            metrics['contrast_role'] = self.contrast['role'].clone()
            metrics['contrast_unresolved'] = (~self.outcome_counted | resolved).clone()
            for key in ('heading_cost', 'region_cost', 'heading_good', 'hand_good'):
                metrics['hand_contrast_' + key] = self.telemetry['hand_contrast_' + key].clone()
            metrics['contrast_heading_active'] = self.contrast.get('heading_weight', self.contrast['forward_weight']) > 0
            metrics['contrast_hand_active'] = self.telemetry['hand_contrast_hand_active'] > 0
            # Retain the internal denominator key; it now counts every valid zone.
            metrics['contrast_zone_seen'], metrics['contrast_zone_required'] = self._zone_progress_counts()
        if getattr(self,'balance_settings',None) is not None:
            flat=self.bank.flat_balance[self.scene_ids];t=self.telemetry
            valid=flat&t['balance_walking']&t['balance_compliant']&~terminated
            self.balance_streak=torch.where(valid,self.balance_streak+1,0)
            metrics.update({'balance/flat':flat,'balance/walking':t['balance_walking'],
                'balance/compliant':t['balance_compliant'],'balance/speed':t['balance_speed'],
                'balance/nominal':((d.qpos[:,22:]-self.nominal[15:]).square().mean(-1).sqrt()<.15)&~t['balance_compliant'],
                'balance/foot_balance':components['foot_balance']*self.dt,
                'balance/bonus':components['flat_balance_posture_bonus']*self.dt,
                'balance/streak':self.balance_streak.clone(),
                'balance/heights':torch.cat((d.qpos[:,2:3],i['positions'][:,5:7,2]),-1)})
        for k,v in self.episode.items():metrics['episode/'+k]=v.clone()
        i['last_joint_vel']=d.qvel[:,6:].clone()
        i['previous_previous_upper']=i['previous_upper'].clone();i['previous_upper']=targets[:,12:].clone()
        if style_now is not None:
            # Transition (s_t, s_t+1) is captured BEFORE autoreset, so terminal steps are real motion.
            from .style_prior import gate_weights
            hs=getattr(self,'_heading_sdf',None)
            if hs is None:hs=torch.full((self.num_envs,4),2.,device=self.device)
            from .style_prior import context_probe_points
            cmd=i['command'][:,1:3];norm=torch.linalg.vector_norm(cmd,dim=-1,keepdim=True)
            yaw=torch.atan2(i['navi'][:,1,0],i['navi'][:,0,0]);facing=torch.stack((yaw.cos(),yaw.sin()),-1)
            direction=torch.where(norm>1e-3,cmd/norm.clamp_min(1e-6),facing)   # standing: probe where it faces
            probes=context_probe_points(i['positions'][:,1,:2],direction)
            psdf=self.bank.sample('sdf',probes,self.scene_ids).reshape(self.num_envs,-1)
            weights,gap=gate_weights(hs,psdf[:,:2].amin(-1),psdf[:,2:].amin(-1))
            first=style_now
            stride=int(getattr(self.style_prior,'stride',1))
            if stride>1:
                # Pairs (s_t+1-k, s_t+1): a 0.1 s stride judges motion, not 50 Hz vibration.
                # Ring of the last k step-start features; worlds younger than k steps get zero weight.
                if getattr(self,'_style_hist',None) is None or self._style_hist.shape[0]!=stride:
                    self._style_hist=torch.zeros((stride,*style_now.shape),device=self.device)
                    self._style_ptr=0;self._style_age=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
                self._style_hist[self._style_ptr]=style_now;self._style_age+=1
                self._style_ptr=(self._style_ptr+1)%stride
                valid=self._style_age>=stride
                first=torch.where(valid[:,None],self._style_hist[self._style_ptr],style_now)
                weights=weights*valid[:,None]
            near=None
            if self.config.get('style_free_near_obstacles'):
                # Hands within 0.2-0.3 m of an obstacle: tucking or raising the arms there is the job, not
                # bad style. The style reward is blended to neutral and these steps are not shown to the
                # discriminator (human walking has the arms down; moving the body away was cheaper).
                clearance=i['sdf'][:,5:7,0].amin(-1)
                blend=((clearance-.20)/.10).clamp(0.,1.);near=1.-blend.square()*(3-2*blend)
            self.style_transition=(first,self._style_features(),weights,near)
            metrics['style/gap_m']=gap
        if getattr(self,'sgs',None) is not None:
            self._sgs_record(done)
            metrics['sgs_config_p']=torch.where(self.sgs_env_config>=0,self.sgs_p[self.sgs_env_config.clamp_min(0)],
                                                torch.full_like(self.sgs_p[:1].expand(self.num_envs),self.sgs['t']))
        # Only physically completed worlds reset; cached terminal observations
        # and terminal rewards retain the transition before reset.
        self.reset(torch.nonzero(done,as_tuple=False).flatten())
        return dict(obs=self.obs,reward=reward,terminated=terminated,truncated=truncated,done=done,
                    terminal_obs=terminal_obs,metrics=metrics)

    def sampling_state(self):
        """Shared, physics-independent state transferable between backends.

        The caller must verify the exact scene-bank hash before transferring
        these arrays: scene indices and curriculum levels belong to that bank.
        Logits are returned up to the irrelevant categorical additive constant.
        """
        state={'pf_episode_ema':self.scene_episode_ema,
               'pf_success_ema':self.scene_success_ema,
               'pf_sampling_logits':torch.where(self.probabilities>0,self.probabilities.log(),-torch.inf),
               'pf_navigation_outcome_counts':self.navigation_counts,
               'pf_contrast_outcome_counts':self.contrast_counts}
        if getattr(self.bank,'width_curriculum',None) is not None:
            state.update(pf_width_curriculum_stage=self.curriculum_stage,
                         pf_width_curriculum_completed=self.curriculum_completed,
                         pf_width_curriculum_goals=self.curriculum_goals)
        if self.bank.levels is not None:
            state.update(pf_hand_curriculum_stage=self.curriculum_stage,
                         pf_hand_curriculum_completed=self.curriculum_completed,
                         pf_hand_curriculum_goals=self.curriculum_goals)
        return {key:value.detach().clone() for key,value in state.items()}

    @torch.no_grad()
    def restore_sampling_state(self,state,*,resample=True):
        """Restore one shared copy of the source sampler after bank-hash checks.

        Physics and temporal histories deliberately restart on a backend
        migration. Resampling draws those fresh episodes from the *preserved*
        curriculum and keeps the original startup horizon staggering. Validate
        every shared array before changing any live task state.
        """
        required={'pf_episode_ema','pf_success_ema','pf_sampling_logits'}
        hand={'pf_hand_curriculum_stage','pf_hand_curriculum_completed','pf_hand_curriculum_goals'}
        optional={'pf_navigation_outcome_counts','pf_contrast_outcome_counts'}
        width=getattr(self.bank,'width_curriculum',None)
        width_keys={'pf_width_curriculum_stage','pf_width_curriculum_completed','pf_width_curriculum_goals'}
        if width is not None:required|=width_keys
        if self.bank.levels is not None:required|=hand
        if not required<=set(state) or set(state)-(required|optional):
            raise ValueError('Incomplete or unknown shared sampling state')

        def array(name,shape,*,integer=False,logits=False):
            value=torch.as_tensor(state[name],device=self.device).detach().clone()
            if value.shape!=shape or value.is_complex() or value.dtype==torch.bool:
                raise ValueError(f'Invalid shared sampling shape/type: {name}')
            finite=torch.isfinite(value)
            if logits:
                if torch.isnan(value).any() or torch.isposinf(value).any() or not finite.any():
                    raise ValueError(f'Invalid shared sampling logits: {name}')
            elif not finite.all() or (value<0).any():
                raise ValueError(f'Invalid shared sampling values: {name}')
            if integer:
                if value.is_floating_point() and not torch.equal(value,value.round()):
                    raise ValueError(f'Noninteger shared sampling counts: {name}')
                value=value.long()
                if (value<0).any():raise ValueError(f'Overflowing shared sampling counts: {name}')
            else:
                value=value.float()
                if not logits and not torch.isfinite(value).all():
                    raise ValueError(f'Overflowing shared sampling values: {name}')
            return value

        episodes=array('pf_episode_ema',(self.bank.count,))
        successes=array('pf_success_ema',(self.bank.count,))
        if (successes>episodes+1e-5).any():raise ValueError('Scene successes exceed completed episodes')
        logits=array('pf_sampling_logits',(self.bank.count,),logits=True)
        probabilities=torch.softmax(logits,dim=0)
        if not torch.isfinite(probabilities).all():raise ValueError('Invalid normalized scene distribution')
        stage=self.curriculum_stage.clone()
        completed=self.curriculum_completed.clone();goals=self.curriculum_goals.clone()
        if self.bank.levels is not None:
            stage=array('pf_hand_curriculum_stage',(),integer=True)
            completed=array('pf_hand_curriculum_completed',(3,),integer=True)
            goals=array('pf_hand_curriculum_goals',(3,),integer=True)
            if stage>2 or (goals>completed).any():raise ValueError('Inconsistent hand curriculum state')

        if width is not None:
            count=len(width['rung_widths_m'])
            stage=array('pf_width_curriculum_stage',(),integer=True)
            completed=array('pf_width_curriculum_completed',(count,),integer=True)
            goals=array('pf_width_curriculum_goals',(count,),integer=True)
            if stage>=count or (goals>completed).any():raise ValueError('Inconsistent width curriculum state')

        # Preserve adaptive weights while checking immutable role/family mass
        # and locked-level support. Specialist hand-only banks have raw mass
        # .5; categorical sampling normalizes it, as it did in the JAX task.
        expected=self.bank.probabilities(torch.ones_like(episodes),stage=stage)
        expected=expected/expected.sum()
        if ((expected==0)&(probabilities!=0)).any():raise ValueError('Sampling enables a locked scene')
        if self.bank.roles is not None:groups=getattr(self.bank,'sampling_ids',self.bank.roles)
        elif self.bank.levels is not None:
            groups=self.bank.groups*2+(self.bank.levels>=0).long()
        else:groups=getattr(self.bank,'groups',None)
        if groups is not None:
            for group in groups.unique():
                selected=groups==group
                if not torch.allclose(probabilities[selected].sum(),expected[selected].sum(),atol=2e-6,rtol=2e-5):
                    raise ValueError('Sampling state changes a fixed scene-group mass')

        counts={}
        for name,shape in (('pf_navigation_outcome_counts',(4,2)),('pf_contrast_outcome_counts',(3,2))):
            if name not in state:continue
            counts[name]=array(name,shape,integer=True)
            if (counts[name][:,1]>counts[name][:,0]).any():raise ValueError('Success counts exceed resolved outcomes')
        navigation=counts.get('pf_navigation_outcome_counts',self.navigation_counts)
        if not torch.equal(navigation[3],navigation[:3].sum(0)):
            raise ValueError('Navigation outcome populations do not sum to the total')

        self.scene_episode_ema=episodes;self.scene_success_ema=successes
        self.probabilities=probabilities
        self.curriculum_stage=stage;self.curriculum_completed=completed;self.curriculum_goals=goals
        self.navigation_counts=navigation.clone()
        self.contrast_counts=counts.get('pf_contrast_outcome_counts',self.contrast_counts).clone()
        if resample:
            horizon_offsets=self.info['wrapper_steps'].clone()
            self.reset()
            self.info['wrapper_steps'].copy_(horizon_offsets)

    def state_dict(self):
        """Torch task state; simulation and learner states are saved separately."""
        names=('info','navigation','contrast','episode','telemetry','obs','scene_ids','scene_episode_ema','scene_success_ema',
               'curriculum_stage','curriculum_completed','curriculum_goals','probabilities','navigation_counts','contrast_counts',
               'policy_ids','role_counts','zone_steps','outcome_counted','episode_reward')
        if getattr(self,'balance_settings',None) is not None:names+=('balance_streak',)
        if hasattr(self,'speed_state'):names+=('speed_state',)
        if hasattr(self,'tolerance_state'):names+=('tolerance_state','tolerance_episode_rung','tolerance_zone_steps')
        if self.analytic_objects is not None:names+=('analytic_object_state',)
        if getattr(self,'sgs',None) is not None:
            names+=('sgs_xy','sgs_yaw','sgs_hist','sgs_count','sgs_ptr','sgs_prior_p','sgs_prior_n','sgs_env_config','sgs_p')
        return {**{name:getattr(self,name) for name in names},'rng':self.generator.get_state()}

    def load_state_dict(self,state):
        expected=self.state_dict()
        if set(state)!=set(expected):raise ValueError('Incomplete or unknown task checkpoint fields')
        def validate(actual,template,name):
            if isinstance(template,dict):
                if not isinstance(actual,dict):raise ValueError(f'Invalid task state mapping: {name}')
                # Telemetry is observational, first populated on the first step. info gains keys while stepping, so a
                # freshly built task lacks some a snapshot has (and the reverse): restore by name, keep fresh entries.
                if name not in ('telemetry','info') and set(actual)!=set(template):raise ValueError(f'Changed task state keys: {name}')
                if name=='info' and set(actual)!=set(template):
                    import json;print(json.dumps(dict(resume_info_keys=dict(only_saved=sorted(set(actual)-set(template)),only_fresh=sorted(set(template)-set(actual))))),flush=True)
                out={k:validate(v,template.get(k,v),name+'.'+k) for k,v in actual.items()}
                if name=='info':out.update({k:v for k,v in template.items() if k not in out})
                return out
            if not isinstance(actual,torch.Tensor) or actual.shape!=template.shape or actual.dtype!=template.dtype:
                raise ValueError(f'Task checkpoint shape/dtype mismatch: {name}')
            return actual.to(self.device).clone()
        restored={k:validate(v,expected[k],k) for k,v in state.items() if k!='rng'}
        if not isinstance(state['rng'],torch.Tensor):raise ValueError('Missing task RNG state')
        restored_objects=None
        if self.analytic_objects is not None:
            from .analytic_objects import AnalyticObjects
            if self.reactive_objects is not None:
                from .reactive import StandingObjects
                restored_objects=StandingObjects(bank=self.reactive_objects.path,num_envs=self.num_envs,model=self.model,device=self.device)
                restored_objects.state=restored['analytic_object_state']
                # Runtime settings live on the instance, not in its state: carry them over (a fresh instance has the
                # defaults -- spot radius 0.3 m, 5 cm retreat, 0.25 reactive fraction until the balancer re-solves).
                for name in ('spot_radius','retreat_success_m','reactive_fraction','walking_fraction','pause_range','episode_length',
                             'mixed_buckets','nominal_reset','repeat_approaches'):
                    if hasattr(self.reactive_objects,name):setattr(restored_objects,name,getattr(self.reactive_objects,name))
            else:restored_objects=AnalyticObjects(**restored['analytic_object_state'])
        # Validate everything before mutating the live task.
        self.generator.set_state(state['rng'].cpu())
        for name,value in restored.items():setattr(self,name,value)
        if restored_objects is not None:
            self.analytic_objects=restored_objects
            if self.reactive_objects is not None:self.reactive_objects=restored_objects
