from smart_cyber_ml.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_synthetic_occupancy


def test_synthetic_data_has_expected_schema() -> None:
    data = generate_synthetic_occupancy(rows=24)
    assert set(FEATURE_COLUMNS).issubset(data.columns)
    assert TARGET_COLUMN in data.columns
    assert data["data_origin"].eq("synthetic_demo").all()
    assert data[TARGET_COLUMN].between(0, 1).all()
