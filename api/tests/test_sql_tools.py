import unittest
from datetime import date

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

import sql_tools


class SqlToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_engine = sql_tools._engine
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        sql_tools._engine = self.engine
        SQLModel.metadata.create_all(self.engine)

    def tearDown(self) -> None:
        self.engine.dispose()
        sql_tools._engine = self.previous_engine

    def test_create_filter_and_list_groups(self) -> None:
        first = sql_tools.create_class(
            {
                "subject": "Matemática",
                "group": "  2A ",
                "hours": 2,
                "date": date(2026, 12, 7),
                "class_taught": True,
                "description": "",
            }
        )
        second = sql_tools.create_class(
            {
                "subject": "Lengua",
                "group": "2A",
                "hours": 1,
                "date": date(2026, 12, 8),
                "class_taught": False,
                "description": "Evaluación",
            }
        )

        self.assertEqual(first["class_id"], 1)
        self.assertEqual(second["class_id"], 2)
        self.assertEqual(
            [item["class_id"] for item in sql_tools.get_classes_by_group("2A")],
            [2],
        )
        self.assertEqual(sql_tools.get_groups(), ["2A"])

    def test_update_ignores_none_and_delete_returns_record(self) -> None:
        class_record = sql_tools.create_class(
            {
                "subject": "Historia",
                "group": "3B",
                "hours": 2,
                "date": date(2026, 12, 7),
                "class_taught": True,
                "description": "Tema inicial",
            }
        )

        updated = sql_tools.update_class(
            class_record["class_id"],
            {"subject": "Historia universal", "description": None},
        )
        deleted = sql_tools.delete_class(class_record["class_id"])

        self.assertEqual(updated["subject"], "Historia universal")
        self.assertEqual(updated["description"], "Tema inicial")
        self.assertEqual(deleted, updated)
        self.assertEqual(sql_tools.get_classes_by_group("3B"), [])

    def test_update_and_delete_raise_for_missing_class(self) -> None:
        with self.assertRaises(sql_tools.ClassNotFoundError):
            sql_tools.update_class(42, {"subject": "No existe"})
        with self.assertRaises(sql_tools.ClassNotFoundError):
            sql_tools.delete_class(42)


if __name__ == "__main__":
    unittest.main()
