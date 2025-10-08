from lib.utils.data_input import Dataset


if __name__ == "__main__":
  file_path_parquet = r"../../lib/Data/test_df.csv"

  #df = pd.read_parquet(file_path_parquet)
  #print(df.columns)

  dataset = Dataset.of(
    "csv",
    file_path=file_path_parquet,
    target_variables=['fluency', 'coherence', 'consistency', 'relevance'],
    dependent_variables=['machine_summary', 'text']
  )

  data = dataset.head()

  i = 0
  for data_point in data:
    print(f"Data Point {i + 1}")
    for k, v in data_point.items():
      print(f"{k}: {v}")
    print("\n")
    i += 1