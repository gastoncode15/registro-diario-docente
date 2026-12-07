import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.tools import agent


class AgentOperationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "agent.csv"
        self.log_patch = patch.object(agent, "LOG_FILE", self.log_path)
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def test_create_requires_all_fields_and_waits_for_confirmation(self) -> None:
        class_data = {
            "subject": "Matemática",
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }

        staged = agent.execute_tool("create_class", class_data)
        self.assertTrue(staged["confirmation_required"])
        self.assertEqual(staged["preview"], class_data)
        self.assertTrue(
            agent.execute_tool(
                "create_class",
                {key: value for key, value in class_data.items() if key != "date"},
            )["error"]
        )

    def test_log_only_appends(self) -> None:
        original = "registro anterior\n"
        self.log_path.write_text(original, encoding="utf-8")

        agent.log_event("user", "nuevo mensaje")

        self.assertTrue(self.log_path.read_text(encoding="utf-8").startswith(original))

    def test_update_verifies_target_and_previews_changes(self) -> None:
        current = {
            "class_id": 7,
            "subject": "Matemática",
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }
        with patch.object(agent, "api_request", return_value=[current]) as api_call:
            staged = agent.execute_tool(
                "update_class",
                {"class_id": 7, "lookup_group": "2A", "hours": 3},
            )

        api_call.assert_called_once_with("GET", "/classes?group=2A")
        self.assertTrue(staged["confirmation_required"])
        self.assertEqual(staged["preview"]["before"], current)
        self.assertEqual(staged["preview"]["after"]["hours"], 3)

    def test_declining_confirmation_does_not_commit(self) -> None:
        operation = {
            "tool": "delete_class",
            "arguments": {"class_id": 7},
        }
        pending = {
            "operation": operation,
            "preview": {"class_id": 7},
        }
        confirmation = agent._confirmation_result(
            "needs_confirmation",
            operation,
            pending["preview"],
            "¿Confirmás?",
        )
        with (
            patch.object(agent, "_run_llm_turn", return_value=(confirmation, pending)),
            patch.object(agent, "commit_pending_operation") as commit,
            patch("builtins.input", side_effect=["eliminá la clase", "no", "salir"]),
        ):
            agent.run_agent()

        commit.assert_not_called()

    def test_confirming_pending_operation_commits_it(self) -> None:
        operation = {
            "tool": "create_class",
            "arguments": {
                "subject": "Matemática",
                "group": "2A",
                "hours": 2,
                "date": "2026-12-07",
                "class_taught": True,
                "description": "Fracciones",
            },
        }
        pending = {
            "operation": operation,
            "preview": operation["arguments"],
        }
        confirmation = agent._confirmation_result(
            "needs_confirmation",
            operation,
            pending["preview"],
            "¿Confirmás?",
        )
        with (
            patch.object(agent, "_run_llm_turn", return_value=(confirmation, pending)),
            patch.object(
                agent,
                "commit_pending_operation",
                return_value={
                    "status": "success",
                    "action": "create_class",
                    "data": {"class_id": 1},
                    "message": "Operación completada.",
                },
            ) as commit,
            patch("builtins.input", side_effect=["registrá la clase", "sí", "salir"]),
        ):
            agent.run_agent()

        commit.assert_called_once_with(operation)


if __name__ == "__main__":
    unittest.main()
