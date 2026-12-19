"""Fail-closed action-EEF source selection; legacy default stays simulator-v1.2."""
SIM_CONTRACT='dual_yam_sim_v1_2'
REAL_CONTRACT='dual_yam_real_v1_legacy1054_20261101'


def validate_action_eef_contract(attrs,expected=SIM_CONTRACT):
    if expected == "arx-x5-real":
        fields = dict(dataset_contract=expected, source_robot="arx_x5", eef_link="link6",
                      eef_reference_frame="base_link_per_arm", eef_quaternion_order="wxyz",
                      eef_position_unit="metre")
        if any(attrs.get(k) != v for k, v in fields.items()):
            raise ValueError("Expected ARX X5 link6 poses in each arm's base frame")
        return
    if expected not in (SIM_CONTRACT,REAL_CONTRACT):
        raise ValueError('Unknown explicit Dual-YAM action-EEF contract')
    declared = attrs.get('dataset_contract')
    public_sim = expected == SIM_CONTRACT and declared == 'dual_yam_sim'
    if declared != expected and not public_sim:
        raise ValueError('use_action_eef requires its explicit selected Dual-YAM contract')
    if expected==REAL_CONTRACT and (attrs.get('eef_link')!='gripper' or attrs.get('eef_reference_frame')!='arm_base'
            or attrs.get('eef_identity_evidence')!='all-frame same-time qpos legacy-gripper FK parity; NOT v12 TCP'):
        raise ValueError('Legacy real-v1 requires audited gripper/arm_base EEF; never simulator TCP')
