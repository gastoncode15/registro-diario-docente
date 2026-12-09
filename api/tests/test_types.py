import unittest

from pydantic import ValidationError

from api.types import ClassCreate


class ClassCreateTests(unittest.TestCase):
    def test_class_taught_defaults_to_true_when_omitted(self) -> None:
        class_data = ClassCreate(
            group="2A",
            hours=2,
            date="2026-12-07",
            description="Fracciones",
        )

        self.assertTrue(class_data.class_taught)

    def test_class_taught_can_be_explicitly_false(self) -> None:
        class_data = ClassCreate(
            group="2A",
            hours=2,
            date="2026-12-07",
            class_taught=False,
            description="Fracciones",
        )

        self.assertFalse(class_data.class_taught)

    def test_subject_is_not_an_accepted_field(self) -> None:
        with self.assertRaises(ValidationError):
            ClassCreate(
                subject="Matemática",
                group="2A",
                hours=2,
                date="2026-12-07",
                description="Fracciones",
            )


if __name__ == "__main__":
    unittest.main()
