import numpy as np
import pandas as pd

# Set seed for reproducible benchmark results
np.random.seed(42)

def generate_hospital_records(
    n_samples: int, 
    age_mean: float, 
    age_std: float, 
    glucose_mean: float, 
    glucose_std: float, 
    bp_mean: float, 
    bp_std: float, 
    hosp_id: str
) -> pd.DataFrame:
    """Generates synthetic patient records with institutional data skew."""
    
    age = np.clip(np.random.normal(age_mean, age_std, n_samples), 18, 90)
    bmi = np.clip(np.random.normal(27, 5.5, n_samples), 16, 48)
    systolic_bp = np.clip(np.random.normal(bp_mean, bp_std, n_samples), 90, 180)
    glucose = np.clip(np.random.normal(glucose_mean, glucose_std, n_samples), 70, 260)
    prior_events = np.random.poisson(lam=0.4 if age_mean < 45 else 1.2, size=n_samples)
    
    # Ground truth risk probability (Logit model)
    logit = (
        -5.2
        + 0.035 * age
        + 0.025 * (bmi - 25)
        + 0.018 * (systolic_bp - 120)
        + 0.014 * (glucose - 100)
        + 0.55 * prior_events
        + np.random.normal(0, 0.4, n_samples)
    )
    
    prob = 1 / (1 + np.exp(-logit))
    readmitted_30d = (prob > 0.5).astype(int)

    df = pd.DataFrame({
        'hospital_id': hosp_id,
        'age': np.round(age, 1),
        'bmi': np.round(bmi, 1),
        'systolic_bp': np.round(systolic_bp, 1),
        'glucose': np.round(glucose, 1),
        'prior_events': prior_events,
        'readmitted_30d': readmitted_30d
    })
    
    return df

if __name__ == "__main__":
    print("Generating non-IID hospital datasets...")

    hosp_a = generate_hospital_records(
        n_samples=2000, age_mean=68, age_std=8, 
        glucose_mean=112, glucose_std=20, 
        bp_mean=142, bp_std=14, hosp_id="Hospital_A"
    )

    hosp_b = generate_hospital_records(
        n_samples=1500, age_mean=35, age_std=10, 
        glucose_mean=96, glucose_std=14, 
        bp_mean=118, bp_std=10, hosp_id="Hospital_B"
    )

    hosp_c = generate_hospital_records(
        n_samples=1500, age_mean=54, age_std=11, 
        glucose_mean=148, glucose_std=32, 
        bp_mean=132, bp_std=15, hosp_id="Hospital_C"
    )

    # Save outputs to data directory
    hosp_a.to_csv("data/hospital_a.csv", index=False)
    hosp_b.to_csv("data/hospital_b.csv", index=False)
    hosp_c.to_csv("data/hospital_c.csv", index=False)

    print("\nDataset generation complete!")
    print(f"Hospital A Readmission Rate: {hosp_a['readmitted_30d'].mean():.2%}")
    print(f"Hospital B Readmission Rate: {hosp_b['readmitted_30d'].mean():.2%}")
    print(f"Hospital C Readmission Rate: {hosp_c['readmitted_30d'].mean():.2%}")
