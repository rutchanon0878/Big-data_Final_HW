import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType
from chispa.dataframe_comparer import assert_df_equality

from src.etl.transformations import filter_valid_transactions


@pytest.fixture(scope="session")
def spark():
    return SparkSession.builder.master("local[1]").appName("test").getOrCreate()


def test_filter_removes_null_amount(spark):
    data = [
        ("TXN1", "2020-01-01", "10"),
        ("TXN2", "2020-01-01", None),
        ("TXN3", "2020-01-01", ""),
    ]

    schema = StructType([
        StructField("transaction_id", StringType(), True),
        StructField("date", StringType(), True),
        StructField("amount", StringType(), True),
    ])

    df = spark.createDataFrame(data, schema)

    result = filter_valid_transactions(df)

    assert result.count() == 1


def test_filter_date_range(spark):
    data = [
        ("TXN1", "2015-12-31", "10"),  # should be removed
        ("TXN2", "2016-01-01", "10"),  # valid
        ("TXN3", "2025-12-31", "10"),  # valid
        ("TXN4", "2026-01-01", "10"),  # should be removed
    ]

    schema = ["transaction_id", "date", "amount"]
    df = spark.createDataFrame(data, schema)

    result = filter_valid_transactions(df)

    assert result.count() == 2


def test_filter_keeps_negative_amount(spark):
    data = [
        ("TXN1", "2020-01-01", "-50"),
    ]

    schema = ["transaction_id", "date", "amount"]
    df = spark.createDataFrame(data, schema)

    result = filter_valid_transactions(df)

    assert result.count() == 1


def test_filter_casts_amount_to_double(spark):
    data = [
        ("TXN1", "2020-01-01", "10"),
    ]

    schema = ["transaction_id", "date", "amount"]
    df = spark.createDataFrame(data, schema)

    result = filter_valid_transactions(df)

    assert dict(result.dtypes)["amount"] == "double"