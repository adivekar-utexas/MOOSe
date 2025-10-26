import pytest
from prompt_moo.data_input import Dataset


@pytest.mark.integration
def test_data_fetching():
    file_path: str = "../expt/summeval/test_df.csv"

    dataset = Dataset.of(
        "csv",
        file_path=file_path,
        target_variables=["fluency", "coherence", "consistency", "relevance"],
        dependent_variables=["machine_summary", "text"],
    )

    assert isinstance(dataset, Dataset), f"Dataset should be of type {Dataset}"

    data = dataset.head()

    i = 0
    for data_point in data:
        print(f"Data Point {i + 1}")
        for k, v in data_point.items():
            assert isinstance(k, str), f"Undefined column name: {k}"
            print(f"{k}: {v}")
        print("\n")
        i += 1


if __name__ == "__main__":
    test_data_fetching()
