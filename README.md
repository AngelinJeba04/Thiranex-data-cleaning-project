# Data Cleaning Project

This project performs a professional cleaning and exploratory analysis of a student performance dataset for the Thiranex Data Analyst Internship.

## Project Objective

The objective of this project is to evaluate the student dataset carefully, clean only what is necessary, preserve data integrity, and document the process in a format suitable for a portfolio submission.

## Dataset Information

- Rows: 395
- Columns: 33
- Missing values: 0
- Duplicate rows: 0
- Dataset type: student performance and background data

## Project Workflow

1. Load the dataset.
2. Inspect structure, data types, and descriptive statistics.
3. Check missing values and duplicate rows.
4. Trim text fields and validate categorical consistency.
5. Validate numeric ranges and data types.
6. Inspect outliers without removing plausible values.
7. Save the cleaned dataset and generate visualizations.
8. Write the project report and summary outputs.

## Data Cleaning Pipeline

- Dataset loading and profiling
- Whitespace trimming
- Categorical normalization
- Type validation
- Missing-value verification
- Duplicate verification
- Outlier inspection
- Validation before saving
- Output generation

## Technologies Used

- Python
- pandas
- numpy
- matplotlib
- seaborn

## Folder Structure

```text
Data_Cleaning_Project/
├── dataset.csv
├── data_cleaning.py
├── cleaned_dataset.csv
├── visualizations/
├── Project_Report.md
├── README.md
└── requirements.txt
```

## Installation Instructions

1. Create and activate the virtual environment.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run

From the `Data_Cleaning_Project` folder, run:

```bash
python data_cleaning.py
```

The script automatically looks for `dataset.csv`, then `student_data.csv`, and then `student_dataset.csv` if needed.

## Outputs Generated

After execution, the project will create:

- `cleaned_dataset.csv` containing the cleaned data
- `visualizations/` containing high-resolution PNG plots
- `Project_Report.md` describing the workflow and findings
- `README.md` documenting the project structure and execution steps

## Key Findings

- The dataset is already clean and well structured.
- No missing values were found.
- No duplicate rows were found.
- Only minor formatting validation was needed.
- Outliers were inspected but not removed because they appear plausible.

## Future Improvements

- Build a predictive model for student performance.
- Add interactive dashboards for deeper exploration.
- Compare academic outcomes across demographic groups.
- Extend the analysis with feature engineering and model interpretation.

## Notes

The dataset was already very clean, so the script only applied necessary and justified transformations. This is intentional and reflects a professional data-quality workflow.
