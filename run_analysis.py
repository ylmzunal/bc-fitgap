import pandas as pd
import time
from dataclasses import asdict
from src.agent.analyst import FitGapAnalyst

def main():
    input_file = "data/requirements.csv"
    output_file = f"data/fitgap_results_{int(time.time())}.xlsx"

    print("Loading requirements...")
    df = pd.read_csv(input_file, header=None, names=["req_id", "requirement"])
    print(f"Found {len(df)} requirements.")

    print("Initializing analyst...")
    analyst = FitGapAnalyst(use_openai=False)

    results = []
    for i, row in df.iterrows():
        req_id = str(row["req_id"])
        req_text = str(row["requirement"])
        print(f"[{i+1}/{len(df)}] Analyzing {req_id}...")

        result = analyst.analyze_requirement(req_id, req_text)
        results.append(asdict(result))
        print(f"  → {result.status} ({result.confidence}) | {result.suggested_module}")

    result_df = pd.DataFrame(results)
    result_df.to_excel(output_file, index=False)
    print(f"\nDone! Results saved to: {output_file}")

    # Özet
    print("\n--- Summary ---")
    print(result_df["status"].value_counts().to_string())

if __name__ == "__main__":
    main()
