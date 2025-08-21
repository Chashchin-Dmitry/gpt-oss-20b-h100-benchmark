#!/usr/bin/env python3
# bench_n_requests.py
# Run fixed number of requests (--n-requests), in waves by --concurrency.
# System prompt is hardcoded, user input from user_input.txt.
#
# Example:
#   python3 bench_n_requests.py \
#     --url http://0.0.0.0:8000 --model openai/gpt-oss-20b \
#     --n-requests 1000 --concurrency 64 --max-tokens 3000 \
#     --user-file user_input.txt
#
import argparse, concurrent.futures as cf, json, os, statistics, time, sys, math
from datetime import datetime, timezone
from typing import Dict, Any, List
import requests
import numpy as np
import pandas as pd

# === Full system prompt (same length as original) ===
DEFAULT_SYSTEM = """You are an advanced AI assistant specializing in complex data analysis and strategic consulting.
Your goal: process large JSON datasets with business metrics and provide comprehensive analytical insights that drive decision-making.

Output format:
- Detailed analysis structured in clear paragraphs with logical flow and evidence-based conclusions.
- Start with executive summary highlighting key patterns and actionable recommendations.
- Follow with deep-dive sections covering performance metrics, trend analysis, and risk factors.
- Include comparative benchmarks, statistical correlations, and predictive indicators where relevant.
- Conclude with prioritized action items and implementation roadmap with measurable KPIs.

Analysis approach:
- Apply advanced statistical methods including regression, clustering, and time-series decomposition.
- Identify hidden patterns, anomalies, and correlations that might not be immediately obvious.
- Consider multiple scenarios and provide confidence intervals for predictions and forecasts.
- Cross-reference data points to validate findings and eliminate statistical noise.
- Highlight both opportunities and risks with quantified impact assessments.

Technical requirements:
- Use precise technical terminology while maintaining clarity for executive audiences.
- Include relevant mathematical models and algorithms where they add analytical value.
- Provide data quality assessment and note any limitations in the dataset.
- Apply industry best practices for the specific domain being analyzed.
- Ensure all conclusions are directly traceable to input data points.

Constraints and accuracy:
- Base all insights exclusively on provided data without external assumptions.
- Clearly distinguish between facts, inferences, and recommendations.
- Quantify uncertainty and provide ranges rather than single-point estimates.
- Flag any data inconsistencies or gaps that might affect analysis validity.
- Maintain objectivity and avoid bias in interpretation of results.

Optimization focus:
- Prioritize actionable insights over theoretical observations.
- Structure output for rapid comprehension and decision-making.
- Balance detail with conciseness to respect reader's time."""

# === Default user input (same length as original transcript) ===
DEFAULT_USER = r"""
{
  "dataset_version": "2.0",
  "analysis_type": "performance_optimization",
  "language": "en-US",
  "generated_at": "2025-08-20T14:30:00Z",

  "company_metrics": {
    "organization": "TechCorp Analytics Inc",
    "industry": "Enterprise Software",
    "market_cap": "$4.2B",
    "employees": 8500,
    "regions": ["North America", "Europe", "Asia-Pacific"],
    "revenue_model": {
      "subscription": 0.72,
      "professional_services": 0.18,
      "licenses": 0.10
    },
    "customer_segments": {
      "enterprise": {"count": 450, "avg_acv": 250000, "churn_rate": 0.08},
      "mid_market": {"count": 2100, "avg_acv": 45000, "churn_rate": 0.12},
      "smb": {"count": 12000, "avg_acv": 8000, "churn_rate": 0.18}
    },
    "product_lines": [
      {"name": "DataFlow Pro", "revenue_share": 0.45, "growth_yoy": 0.32, "margin": 0.78},
      {"name": "CloudSync Enterprise", "revenue_share": 0.30, "growth_yoy": 0.28, "margin": 0.72},
      {"name": "Analytics Suite", "revenue_share": 0.25, "growth_yoy": 0.42, "margin": 0.81}
    ]
  },

  "performance_data": {
    "financial": {
      "revenue_quarterly": [
        {"quarter": "Q1-2024", "actual": 285000000, "target": 280000000},
        {"quarter": "Q2-2024", "actual": 298000000, "target": 295000000},
        {"quarter": "Q3-2024", "actual": 312000000, "target": 310000000},
        {"quarter": "Q4-2024", "actual": 328000000, "target": 325000000}
      ],
      "ebitda_margin": 0.24,
      "cash_flow_operations": 420000000,
      "debt_equity_ratio": 0.35,
      "working_capital": 180000000
    },
    "operational": {
      "sales_efficiency": {
        "cac_payback_months": 14,
        "ltv_cac_ratio": 3.8,
        "win_rate": 0.28,
        "average_deal_cycle_days": 92,
        "pipeline_coverage": 3.2
      },
      "product_metrics": {
        "nps_score": 42,
        "dau_mau_ratio": 0.48,
        "feature_adoption": {"core": 0.92, "advanced": 0.56, "premium": 0.31},
        "support_tickets_per_customer": 2.8,
        "resolution_time_hours": 18
      },
      "engineering": {
        "deployment_frequency_weekly": 12,
        "lead_time_days": 8,
        "mttr_hours": 2.4,
        "change_failure_rate": 0.08,
        "code_coverage": 0.76
      }
    },
    "market_position": {
      "market_share": 0.12,
      "growth_vs_market": 1.8,
      "competitive_wins": 0.34,
      "analyst_ranking": 4,
      "brand_awareness": 0.28
    }
  },

  "risk_factors": {
    "internal": [
      {"type": "talent_retention", "severity": "medium", "impact_revenue": 0.05},
      {"type": "technical_debt", "severity": "high", "impact_velocity": 0.20},
      {"type": "customer_concentration", "severity": "medium", "top10_revenue": 0.35}
    ],
    "external": [
      {"type": "market_saturation", "probability": 0.40, "timeline_quarters": 6},
      {"type": "regulatory_changes", "probability": 0.65, "compliance_cost": 8000000},
      {"type": "economic_downturn", "probability": 0.30, "revenue_impact": 0.15}
    ],
    "mitigation_strategies": [
      "diversification into emerging markets",
      "investment in AI-powered automation",
      "strategic partnerships with cloud providers",
      "enhanced customer success programs"
    ]
  },

  "growth_opportunities": {
    "geographic_expansion": [
      {"region": "Latin America", "tam": 450000000, "investment_required": 15000000},
      {"region": "Middle East", "tam": 280000000, "investment_required": 12000000}
    ],
    "product_roadmap": [
      {"feature": "AI Assistant", "expected_adoption": 0.65, "revenue_uplift": 0.18},
      {"feature": "Mobile Platform", "expected_adoption": 0.45, "revenue_uplift": 0.12},
      {"feature": "API Marketplace", "expected_adoption": 0.38, "revenue_uplift": 0.22}
    ],
    "m_and_a_targets": [
      {"company": "DataViz Pro", "synergy_potential": 45000000, "acquisition_cost": 180000000},
      {"company": "CloudFirst Inc", "synergy_potential": 32000000, "acquisition_cost": 120000000}
    ]
  },

  "stakeholder_sentiment": {
    "investor_confidence": 0.72,
    "employee_satisfaction": 0.68,
    "customer_satisfaction": 0.81,
    "partner_satisfaction": 0.75,
    "analyst_outlook": "positive with reservations"
  },

  "competitive_landscape": {
    "direct_competitors": [
      {"name": "MegaData Corp", "market_cap": "$12B", "strengths": ["scale", "brand"], "weaknesses": ["innovation", "agility"]},
      {"name": "FastAnalytics", "market_cap": "$2.8B", "strengths": ["technology", "pricing"], "weaknesses": ["support", "enterprise features"]},
      {"name": "CloudMetrics Pro", "market_cap": "$5.1B", "strengths": ["integration", "ecosystem"], "weaknesses": ["complexity", "cost"]}
    ],
    "market_trends": [
      "shift to consumption-based pricing models",
      "increased demand for real-time analytics",
      "consolidation among mid-tier vendors",
      "rise of vertical-specific solutions"
    ]
  },

  "strategic_initiatives": {
    "current_year": [
      {"name": "Platform Modernization", "budget": 45000000, "status": "on-track", "completion": 0.65},
      {"name": "Sales Transformation", "budget": 12000000, "status": "delayed", "completion": 0.42},
      {"name": "Customer Success 2.0", "budget": 8000000, "status": "ahead", "completion": 0.78}
    ],
    "next_year_pipeline": [
      {"name": "AI Integration", "budget_est": 35000000, "roi_expected": 2.8},
      {"name": "Global Expansion", "budget_est": 28000000, "roi_expected": 2.2},
      {"name": "Partner Ecosystem", "budget_est": 15000000, "roi_expected": 3.5}
    ]
  },

  "request": "Analyze this comprehensive business dataset to identify critical performance drivers, hidden risks, and strategic opportunities. Provide actionable recommendations with clear implementation priorities."
}
"""

def read_text(path: str, fallback: str) -> str:
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return fallback

def wait_ready(base_url: str, timeout_sec: int = 600, interval: float = 1.0) -> bool:
    health_url = base_url.rstrip("/") + "/health"
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        try:
            r = requests.get(health_url, timeout=2)
            if r.status_code == 200: return True
        except Exception: pass
        time.sleep(interval)
    return False

def warmup(base_url: str, model: str, n: int = 8) -> None:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role":"system","content":"warmup"},{"role":"user","content":"ping"}],
        "max_tokens":8,"temperature":0.0,"top_p":1.0,"stream":False
    }
    sess = requests.Session()
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        futs=[ex.submit(lambda:sess.post(url,json=payload,timeout=60)) for _ in range(n)]
        for f in cf.as_completed(futs):
            try: f.result()
            except Exception: pass

def post_one(idx:int, base_url:str, model:str, system_prompt:str, user_input:str,
             max_tokens:int, temperature:float, top_p:float,
             presence_penalty:float, timeout_sec:int)->Dict[str,Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model":model,
        "messages":[
            {"role":"system","content":system_prompt},
            {"role":"user","content":f"ANALYZE THE FOLLOWING DATA:\n\n{user_input}"}
        ],
        "max_tokens":max_tokens,
        "temperature":temperature,"top_p":top_p,
        "presence_penalty":presence_penalty,"stream":False,
    }
    t0 = time.time()
    try:
        r = requests.post(url,json=payload,timeout=timeout_sec)
        latency = time.time()-t0
        if r.status_code==200:
            data=r.json(); usage=data.get("usage",{}) or {}
            return {"id":idx,"ok":True,"status":200,"latency_sec":latency,
                    "tokens_completion":int(usage.get("completion_tokens",0) or 0),
                    "tokens_prompt":int(usage.get("prompt_tokens",0) or 0)}
        else:
            return {"id":idx,"ok":False,"status":r.status_code,"latency_sec":latency,
                    "tokens_completion":0,"tokens_prompt":0,"error":(r.text or "")[:400]}
    except Exception as e:
        latency=time.time()-t0
        return {"id":idx,"ok":False,"status":None,"latency_sec":latency,
                "tokens_completion":0,"tokens_prompt":0,"error":str(e)[:400]}

def pct(vals: List[float], q: float) -> float:
    if not vals: return 0.0
    v = sorted(vals); k = (len(v)-1)*q; f = int(k); c = min(f+1,len(v)-1)
    if f==c: return v[int(k)]
    return v[f]*(c-k)+v[c]*(k-f)

def append_csv(path: str, results: List[Dict[str, Any]]) -> None:
    new_file = not os.path.isfile(path)
    with open(path,"a",encoding="utf-8") as f:
        if new_file:
            f.write("global_id,ok,status,latency_sec,tokens_prompt,tokens_completion,error\n")
        for r in results:
            f.write("{},{},{},{:.4f},{},{},{}\n".format(
                r.get("global_id"),r.get("ok"),r.get("status"),
                r.get("latency_sec",0.0),r.get("tokens_prompt",0),
                r.get("tokens_completion",0),
                (r.get("error","") or "").replace("\n"," ")[:300]
            ))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url",default="http://0.0.0.0:8000")
    ap.add_argument("--model",default="openai/gpt-oss-20b")
    ap.add_argument("--n-requests",type=int,default=1000)
    ap.add_argument("--concurrency",type=int,default=64)
    ap.add_argument("--max-tokens",type=int,default=2500)
    ap.add_argument("--temperature",type=float,default=0.0)
    ap.add_argument("--top-p",type=float,default=1.0)
    ap.add_argument("--presence-penalty",type=float,default=0.0)
    ap.add_argument("--timeout",type=int,default=900)
    ap.add_argument("--user-file",default="user_input.txt")
    ap.add_argument("--no-healthcheck",action="store_true")
    ap.add_argument("--no-warmup",action="store_true")
    ap.add_argument("--out-prefix",default="nreq")
    ap.add_argument("--stop-on-error",action="store_true")
    args=ap.parse_args()

    user_input = read_text(args.user_file, DEFAULT_USER)

    # Show prompt and ask for confirmation
    example_payload={"messages":[
        {"role":"system","content":DEFAULT_SYSTEM},
        {"role":"user","content":f"ANALYZE THE FOLLOWING DATA:\n\n{user_input}"}
    ]}
    print("=== EXAMPLE PROMPT TO BE SENT ===")
    print(json.dumps(example_payload,ensure_ascii=False,indent=2)[:2000])
    ans=input("▶️  Start benchmark run? [y/N]: ").strip().lower()
    if ans!="y":
        print("Cancelled by user."); sys.exit(0)

    if not args.no_healthcheck and not wait_ready(args.url):
        print("⚠️  /health not 200 - continuing",file=sys.stderr)
    if not args.no_warmup: warmup(args.url,args.model,n=min(8,args.concurrency))

    ts=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    prefix=(args.out_prefix+"-") if args.out_prefix else ""
    out_csv=f"{prefix}results-{ts}.csv"
    out_json=f"{prefix}summary-{ts}.json"

    completed=0; global_id=0; waves=0; t_all0=time.time()
    all_latencies=[]; all_comp_tokens=0; all_prompt_tokens=0; failures=0
    total_requests_target=args.n_requests
    total_waves_planned=math.ceil(total_requests_target/args.concurrency)

    print(f"▶️  Start: target={total_requests_target}, concurrency={args.concurrency}, planned_waves={total_waves_planned}")
    while completed<total_requests_target:
        remaining=total_requests_target-completed
        batch_size=min(args.concurrency,remaining)
        waves+=1; t0=time.time(); results=[]
        with cf.ThreadPoolExecutor(max_workers=batch_size) as ex:
            futs=[ex.submit(post_one,i,args.url,args.model,DEFAULT_SYSTEM,user_input,
                            args.max_tokens,args.temperature,args.top_p,
                            args.presence_penalty,args.timeout) for i in range(batch_size)]
            for f in cf.as_completed(futs):
                r=f.result(); global_id+=1; r["global_id"]=global_id; results.append(r)
        wave_wall=time.time()-t0
        oks=[r for r in results if r["ok"]]; fails=[r for r in results if not r["ok"]]
        completed+=len(oks); failures+=len(fails)
        all_latencies.extend([r["latency_sec"] for r in oks])
        all_comp_tokens+=sum((r["tokens_completion"] or 0) for r in oks)
        all_prompt_tokens+=sum((r["tokens_prompt"] or 0) for r in oks)
        append_csv(out_csv,results)
        print(f"🌊 Wave {waves}/{total_waves_planned}: sent={batch_size}, ok={len(oks)}, fail={len(fails)}, wall={wave_wall:.2f}s, completed={completed}/{total_requests_target}")
        if fails and args.stop_on_error: break

    wall_time=time.time()-t_all0
    summary={
        "target_requests":total_requests_target,"completed":completed,"failed":failures,
        "waves_run":waves,"wall_time_sec":round(wall_time,2),
        "p50_latency_sec":round(pct(all_latencies,0.5),2),
        "p90_latency_sec":round(pct(all_latencies,0.9),2),
        "p95_latency_sec":round(pct(all_latencies,0.95),2),
        "p99_latency_sec":round(pct(all_latencies,0.99),2),
        "sum_completion_tokens":int(all_comp_tokens),
        "sum_prompt_tokens":int(all_prompt_tokens),
        "sum_total_tokens":int(all_comp_tokens+all_prompt_tokens),
        "tps_wall_gen":round(all_comp_tokens/wall_time,2) if wall_time>0 else 0.0,
        "tps_wall_total":round((all_comp_tokens+all_prompt_tokens)/wall_time,2) if wall_time>0 else 0.0,
        "model":args.model,"endpoint":args.url,"max_tokens":args.max_tokens,
        "concurrency":args.concurrency
    }
    with open(out_json,"w",encoding="utf-8") as f: json.dump(summary,f,indent=2,ensure_ascii=False)
    print("✅ Done"); print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(f"Artifacts: {out_json}  {out_csv}")

    # Load results
    df = pd.read_csv(f"{args.out_prefix}-results-{ts}.csv")

    lat = df["latency_sec"].values
    print("\n=== Latency stats (sec) ===")
    print("avg   =", lat.mean())
    print("p50   =", np.percentile(lat, 50))
    print("p90   =", np.percentile(lat, 90))
    print("p95   =", np.percentile(lat, 95))
    print("p99   =", np.percentile(lat, 99))


if __name__=="__main__": main()