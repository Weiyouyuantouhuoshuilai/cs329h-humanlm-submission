"""Free proposals only. A is complete; B has a separate, unapproved US20 evaluation proposal."""
import argparse,json,math
from .judge_profile import profile_identity,frozen_judges

def proposal(pod_hourly_rate=None,pod_hours=1,scope='A'):
    if not math.isfinite(pod_hours) or pod_hours<=0:raise ValueError('Positive bounded lease hours required')
    if pod_hourly_rate is not None and (not math.isfinite(pod_hourly_rate) or pod_hourly_rate<=0):raise ValueError('Actual positive whole-Pod hourly quote required')
    common={'approved':False,'judge_protocol':frozen_judges()['protocol_id'],'judges_sha256':profile_identity(),
        'B_status':'prompt_approved_entry_ready_pending_new_budget','new_training_steps':0,
        'quote_checked_date':'2026-12-02','quote_sources':['https://openrouter.ai/openai/gpt-oss-120b','https://modal.com/pricing']}
    if scope=='B':
        from .io import read_json
        from pathlib import Path
        return read_json(Path(__file__).resolve().parents[2]/'research/proposals/B500-statev1.json')
    if scope=='A':return {**common,'scope':'A_completed_cached_results','new_API_calls':0,'new_GPU_calls':0,
        'new_cloud_CPU_calls':0,'total_new_cost_usd':0,'requires_Pod':False,
        'entry':'scripts/report_A_baseline.py','optional_remote_replay_cap_usd':1,
        'optional_remote_replay_note':'Not required for A completion; separate unapproved CPU-only proposal.'}
    if scope!='groups':raise ValueError('Only A or group diagnostic is currently proposed; no B budget')
    lease=None if pod_hourly_rate is None else pod_hourly_rate*pod_hours
    return {**common,'scope':'four_candidate_validation_only','groups':56,'candidates_per_group':4,
        'nominal_calls':168,'maximum_API_attempts':504,'API_service_storage_reserve_cap_usd':5,
        'expected_API_scenario_usd':168*(4000*.05+6000*.25)/1e6,
        'scenario_note':'Assumed 4k input + 6k output tokens per call including reasoning; not measured group cost.',
        'coordinator':'Prepared Pod CPU entry; 2vCPU / 8GiB is enough; no new policy GPU or judge weight download.',
        'pod_actual_whole_lease_usd_per_hour':pod_hourly_rate,'lease_max_hours':pod_hours,
        'lease_ceiling_usd':lease,'total_proposed_cap_usd':None if lease is None else 5+lease,
        'no_dedicated_8GPU_Pod_recommended':True,
        'next_gate':'Bind an actual coordinator quote and total budget before paid execution; do not reuse old authorizations.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scope',choices=['A','B','groups'],default='A')
    p.add_argument('--pod-hourly-rate',type=float);p.add_argument('--pod-hours',type=float,default=1)
    a=p.parse_args();print(json.dumps(proposal(a.pod_hourly_rate,a.pod_hours,a.scope),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
