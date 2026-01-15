from __future__ import annotations

import typing as t

from sqlglot import exp

from sqlmesh.core.engine_adapter.postgres import PostgresEngineAdapter

if t.TYPE_CHECKING:
    from sqlmesh.core._typing import TableName


class PgLakeEngineAdapter(PostgresEngineAdapter):
    """
    Engine adapter for pg_lake - Postgres with Iceberg table format support.

    pg_lake stores data in object storage using Iceberg format, requiring
    the USING iceberg clause for table creation.

    Note: Uses 'postgres' dialect for SQL generation since pg_lake is
    Postgres-compatible. The adapter name 'pg_lake' is used for identification
    and routing purposes.
    """

    DIALECT = "postgres"

    def _create_table(
        self,
        table_name_or_schema: t.Union[exp.Schema, TableName],
        expression: t.Optional[exp.Expression],
        exists: bool = True,
        replace: bool = False,
        target_columns_to_types: t.Optional[t.Dict[str, exp.DataType]] = None,
        table_description: t.Optional[str] = None,
        column_descriptions: t.Optional[t.Dict[str, str]] = None,
        table_kind: t.Optional[str] = None,
        track_rows_processed: bool = True,
        **kwargs: t.Any,
    ) -> None:
        """Creates a table with USING iceberg clause."""

        # Only add USING iceberg for tables, not for views or materialized views
        if table_kind is not None and table_kind.upper() != "TABLE":
            # For views, use parent implementation
            return super()._create_table(
                table_name_or_schema,
                expression,
                exists,
                replace,
                target_columns_to_types,
                table_description,
                column_descriptions,
                table_kind,
                track_rows_processed,
                **kwargs,
            )

        # Build the CREATE TABLE expression using parent method
        create_exp = self._build_create_table_exp(
            table_name_or_schema,
            expression,
            exists,
            replace,
            target_columns_to_types,
            table_description,
            table_kind,
            **kwargs,
        )

        # Generate SQL and inject USING iceberg clause
        sql = self._to_sql(create_exp)

        # Find the position to insert USING ICEBERG
        # It should go after the table definition but before AS (for CTAS)
        if " AS " in sql:
            # For CREATE TABLE ... AS SELECT, insert before AS
            sql = sql.replace(" AS ", " USING ICEBERG AS ", 1)
        else:
            # For regular CREATE TABLE, append at the end
            sql = sql.rstrip(";") + " USING ICEBERG"

        # Execute the modified SQL
        self.execute(
            sql,
            track_rows_processed=track_rows_processed,
        )

        # Extract table name to clear cache
        table_name = (
            table_name_or_schema.this
            if isinstance(table_name_or_schema, exp.Schema)
            else table_name_or_schema
        )
        self._clear_data_object_cache(table_name)

    def _create_table_like(
        self,
        target_table_name: TableName,
        source_table_name: TableName,
        exists: bool,
        **kwargs: t.Any,
    ) -> None:
        """Create a table like another table, with USING iceberg."""
        # Create the base CREATE TABLE LIKE expression
        create_exp = exp.Create(
            this=exp.Schema(
                this=exp.to_table(target_table_name),
                expressions=[
                    exp.LikeProperty(
                        this=exp.to_table(source_table_name),
                        expressions=[exp.Property(this="INCLUDING", value=exp.Var(this="ALL"))],
                    )
                ],
            ),
            kind="TABLE",
            exists=exists,
        )

        # Generate SQL and add USING iceberg
        sql = self._to_sql(create_exp)
        sql = sql.rstrip(";") + " USING ICEBERG"

        self.execute(sql)
