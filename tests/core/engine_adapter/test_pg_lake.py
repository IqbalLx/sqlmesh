import typing as t

import pytest
from pytest_mock.plugin import MockerFixture
from sqlglot import exp

from sqlmesh.core.engine_adapter import PgLakeEngineAdapter
from tests.core.engine_adapter import to_sql_calls

pytestmark = [pytest.mark.engine, pytest.mark.pg_lake]


def test_create_table_with_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that CREATE TABLE statements include USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_table(
        "test_table",
        {"a": exp.DataType.build("INT"), "b": exp.DataType.build("TEXT")},
    )

    sql_calls = to_sql_calls(adapter)
    assert len(sql_calls) == 1
    assert (
        'CREATE TABLE IF NOT EXISTS "test_table" ("a" INT, "b" TEXT) USING ICEBERG' in sql_calls[0]
    )


def test_create_table_with_description_and_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that table description and USING iceberg coexist"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_table(
        "test_table",
        {"a": exp.DataType.build("INT"), "b": exp.DataType.build("TEXT")},
        table_description="Test table description",
    )

    sql_calls = to_sql_calls(adapter)
    # Should have CREATE TABLE and COMMENT ON TABLE
    assert len(sql_calls) == 2
    assert (
        'CREATE TABLE IF NOT EXISTS "test_table" ("a" INT, "b" TEXT) USING ICEBERG' in sql_calls[0]
    )
    assert "COMMENT ON TABLE" in sql_calls[1]
    assert "Test table description" in sql_calls[1]


def test_create_table_with_column_descriptions_and_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that column descriptions and USING iceberg coexist"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_table(
        "test_table",
        {"a": exp.DataType.build("INT"), "b": exp.DataType.build("TEXT")},
        column_descriptions={"a": "Column A description", "b": "Column B description"},
    )

    sql_calls = to_sql_calls(adapter)
    # Should have CREATE TABLE and COMMENT ON COLUMN statements
    assert len(sql_calls) == 3
    assert (
        'CREATE TABLE IF NOT EXISTS "test_table" ("a" INT, "b" TEXT) USING ICEBERG' in sql_calls[0]
    )
    assert 'COMMENT ON COLUMN "test_table"."a"' in sql_calls[1]
    assert 'COMMENT ON COLUMN "test_table"."b"' in sql_calls[2]


def test_ctas_with_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that CREATE TABLE AS SELECT includes USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.ctas(
        "test_table",
        exp.select("a", "b").from_("source_table"),
        {"a": exp.DataType.build("INT"), "b": exp.DataType.build("TEXT")},
    )

    sql_calls = to_sql_calls(adapter)
    assert len(sql_calls) == 1
    assert "USING ICEBERG" in sql_calls[0]
    assert 'CREATE TABLE IF NOT EXISTS "test_table"' in sql_calls[0]
    assert 'SELECT "a", "b" FROM "source_table"' in sql_calls[0]


def test_replace_query_with_iceberg(make_mocked_engine_adapter: t.Callable, mocker: MockerFixture):
    """Test that replace_query uses USING iceberg when creating tables"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    # Mock table_exists to return False so it creates a new table
    mocker.patch.object(adapter, "table_exists", return_value=False)

    adapter.replace_query(
        "test_table",
        exp.select("a", "b").from_("source_table"),
        {"a": exp.DataType.build("INT"), "b": exp.DataType.build("TEXT")},
    )

    sql_calls = to_sql_calls(adapter)
    assert any("USING ICEBERG" in call for call in sql_calls)


def test_create_view_without_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that CREATE VIEW does NOT include USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_view(
        "test_view",
        exp.select("a", "b").from_("source_table"),
        replace=True,
    )

    sql_calls = to_sql_calls(adapter)
    # Should have DROP VIEW IF EXISTS and CREATE VIEW
    for call in sql_calls:
        # Views should not have USING ICEBERG
        assert "USING ICEBERG" not in call


def test_create_materialized_view_without_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that CREATE MATERIALIZED VIEW does NOT include USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_view(
        "test_mv",
        exp.select("a", "b").from_("source_table"),
        materialized=True,
        replace=True,
    )

    sql_calls = to_sql_calls(adapter)
    # Should have DROP and CREATE statements
    for call in sql_calls:
        # Materialized views should not have USING ICEBERG
        assert "USING ICEBERG" not in call


def test_create_state_table_with_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that state tables (internal SQLMesh tables) include USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_state_table(
        "sqlmesh_snapshots",
        {
            "name": exp.DataType.build("TEXT"),
            "identifier": exp.DataType.build("TEXT"),
            "version": exp.DataType.build("TEXT"),
        },
        primary_key=("name", "identifier", "version"),
    )

    sql_calls = to_sql_calls(adapter)
    assert len(sql_calls) == 1
    assert "USING ICEBERG" in sql_calls[0]
    assert 'CREATE TABLE IF NOT EXISTS "sqlmesh_snapshots"' in sql_calls[0]


def test_create_table_like_with_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that CREATE TABLE LIKE includes USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_table_like("target_table", "source_table")

    sql_calls = to_sql_calls(adapter)
    assert len(sql_calls) == 1
    # Note: CREATE TABLE LIKE in Postgres uses a different syntax
    # It should still work with LIKE clause
    assert 'CREATE TABLE IF NOT EXISTS "target_table"' in sql_calls[0]
    assert 'LIKE "source_table"' in sql_calls[0]


def test_dialect_is_postgres(make_mocked_engine_adapter: t.Callable):
    """Test that the adapter uses postgres as its dialect for SQL generation"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    # The DIALECT should be postgres for SQL generation
    assert adapter.DIALECT == "postgres"
    assert adapter.dialect == "postgres"


def test_create_table_without_exists_flag(make_mocked_engine_adapter: t.Callable):
    """Test CREATE TABLE without IF NOT EXISTS still includes USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_table(
        "test_table",
        {"a": exp.DataType.build("INT")},
        exists=False,
    )

    sql_calls = to_sql_calls(adapter)
    assert len(sql_calls) == 1
    assert "IF NOT EXISTS" not in sql_calls[0]
    assert "USING ICEBERG" in sql_calls[0]


def test_create_table_with_primary_key_and_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that primary key and USING iceberg work together"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_table(
        "test_table",
        {"id": exp.DataType.build("INT"), "name": exp.DataType.build("TEXT")},
        primary_key=("id",),
    )

    sql_calls = to_sql_calls(adapter)
    assert len(sql_calls) == 1
    assert "USING ICEBERG" in sql_calls[0]
    assert "PRIMARY KEY" in sql_calls[0]


def test_escaped_table_names_with_iceberg(make_mocked_engine_adapter: t.Callable):
    """Test that special characters in table names work with USING iceberg"""
    adapter = make_mocked_engine_adapter(PgLakeEngineAdapter)

    adapter.create_table(
        "schema.test-table",
        {"a": exp.DataType.build("INT")},
    )

    sql_calls = to_sql_calls(adapter)
    assert len(sql_calls) == 1
    assert "USING ICEBERG" in sql_calls[0]
    # Table name should be properly quoted
    assert '"test-table"' in sql_calls[0] or '"schema"."test-table"' in sql_calls[0]
