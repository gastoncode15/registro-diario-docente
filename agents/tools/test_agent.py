from contextlib import redirect_stderr
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from agents import agent


class AgentOperationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "agent.csv"
        self.log_patch = patch.object(agent, "LOG_FILE", self.log_path)
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def test_create_requires_non_optional_fields_and_waits_for_confirmation(self) -> None:
        class_data = {
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }

        staged = agent.execute_tool("create_class", class_data)
        self.assertTrue(staged["confirmation_required"])
        self.assertEqual(staged["preview"], class_data)
        self.assertNotIn(
            "class_taught",
            next(
                tool["function"]
                for tool in agent.TOOLS
                if tool["function"]["name"] == "create_class"
            )["parameters"]["required"],
        )
        self.assertTrue(
            agent.execute_tool(
                "create_class",
                {key: value for key, value in class_data.items() if key != "date"},
            )["error"]
        )

    def test_create_defaults_class_taught_to_true_when_omitted(self) -> None:
        class_data = {
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "description": "Fracciones",
        }

        staged = agent.execute_tool("create_class", class_data)

        self.assertTrue(staged["preview"]["class_taught"])
        self.assertEqual(staged["operation"]["arguments"]["class_taught"], True)

    def test_create_preserves_explicit_false_class_taught(self) -> None:
        class_data = {
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": False,
            "description": "Fracciones",
        }

        staged = agent.execute_tool("create_class", class_data)

        self.assertFalse(staged["preview"]["class_taught"])

    def test_call_llm_retries_groq_tool_use_failure_once(self) -> None:
        class ToolUseFailure(Exception):
            code = "tool_use_failed"

        response = object()
        client = Mock()
        client.chat.completions.create.side_effect = [ToolUseFailure(), response]
        with (
            patch.object(agent, "BadRequestError", ToolUseFailure),
            patch.object(agent, "get_client", return_value=client),
        ):
            result = agent.call_llm([])

        self.assertIs(result, response)
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_llm_failure_is_logged_and_returned_without_crashing(self) -> None:
        with patch.object(agent, "call_llm", side_effect=agent.OpenAIError("provider error")):
            result, pending = agent._run_llm_turn([])

        self.assertIsNone(pending)
        self.assertEqual(result["status"], "error")
        log_content = self.log_path.read_text(encoding="utf-8")
        self.assertIn("llm_error", log_content)
        self.assertIn("OpenAIError", log_content)

    def test_api_invalid_success_body_is_reported_as_uncertain(self) -> None:
        response = MagicMock()
        response.status = 201
        response.read.return_value = b"not-json"
        response.__enter__.return_value = response
        with patch.object(agent, "urlopen", return_value=response):
            result = agent.api_request("POST", "/classes", {"group": "Test"})

        self.assertTrue(result["error"])
        self.assertTrue(result["outcome_unknown"])
        self.assertIn("no se puede confirmar", result["detail"])

    def test_commit_does_not_report_success_for_incomplete_api_response(self) -> None:
        operation = {
            "tool": "create_class",
            "arguments": {
                "group": "2A",
                "hours": 2,
                "date": "2026-12-07",
                "class_taught": True,
                "description": "Fracciones",
            },
        }
        with patch.object(agent, "api_request", return_value={"class_id": 7}):
            result = agent.commit_pending_operation(operation)

        self.assertEqual(result["status"], "error")
        self.assertIn("no confirmó el resultado", result["message"])

    def test_api_rejection_details_are_shown_to_user(self) -> None:
        operation = {
            "tool": "create_class",
            "arguments": {
                "group": "2A",
                "hours": 2,
                "date": "2026-12-07",
                "class_taught": True,
                "description": "Fracciones",
            },
        }
        with patch.object(
            agent,
            "api_request",
            return_value={
                "error": True,
                "status": 422,
                "detail": {"hours": "must be non-negative"},
            },
        ):
            result = agent.commit_pending_operation(operation)

        output = agent._format_response(result)
        self.assertEqual(result["status"], "error")
        self.assertIn("rechazó la operación", output)
        self.assertIn("must be non-negative", output)

    def test_create_and_delete_require_confirmed_api_success_shapes(self) -> None:
        class_record = {
            "class_id": 7,
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }
        create = {
            "tool": "create_class",
            "arguments": {
                key: value for key, value in class_record.items() if key != "class_id"
            },
        }
        delete = {"tool": "delete_class", "arguments": {"class_id": 7}}
        with patch.object(
            agent,
            "api_request",
            side_effect=[class_record, {"success": True, "class": class_record}],
        ):
            create_result = agent.commit_pending_operation(create)
            delete_result = agent.commit_pending_operation(delete)

        self.assertEqual(create_result["status"], "success")
        self.assertEqual(delete_result["status"], "success")
        self.assertIn("Operación completada", agent._format_response(create_result))
        self.assertIn("Operación completada", agent._format_response(delete_result))

    def test_list_classes_rejects_incomplete_api_records(self) -> None:
        with patch.object(agent, "api_request", return_value=[{"class_id": 7}]):
            result = agent.execute_tool("list_classes", {"group": "2A"})

        self.assertTrue(result["error"])
        self.assertIn("inválida", result["detail"])

    def test_tool_error_is_returned_to_user_without_another_model_turn(self) -> None:
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="create_class", arguments="{}"),
        )
        message = SimpleNamespace(
            tool_calls=[tool_call],
            content=None,
            model_dump=lambda **_: {"role": "assistant", "tool_calls": []},
        )
        with (
            patch.object(
                agent,
                "call_llm",
                return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)]),
            ) as call_llm,
            patch.object(
                agent,
                "execute_tool",
                return_value={"error": True, "detail": "Falta el grupo."},
            ),
        ):
            result, pending = agent._run_llm_turn([])

        self.assertIsNone(pending)
        self.assertEqual(result["status"], "error")
        self.assertIn("Falta el grupo.", agent._format_response(result))
        call_llm.assert_called_once()

    def test_log_write_failure_is_reported_without_interrupting_workflow(self) -> None:
        stderr = StringIO()
        with patch.object(agent, "LOG_FILE", Path(self.temp_dir.name)), redirect_stderr(stderr):
            agent.log_event("user", "message")

        self.assertIn("no se pudo escribir el log", stderr.getvalue())

    def test_log_only_appends(self) -> None:
        original = "registro anterior\n"
        self.log_path.write_text(original, encoding="utf-8")

        agent.log_event("user", "nuevo mensaje")

        self.assertTrue(self.log_path.read_text(encoding="utf-8").startswith(original))

    def test_class_responses_are_rendered_as_ordered_tables(self) -> None:
        record = {
            "class_id": 7,
            "group": "2A",
            "hours": 2,
            "date": "2026-12-07",
            "class_taught": True,
            "description": "Fracciones",
        }

        output = agent._format_response(
            {
                "status": "message",
                "action": "list_classes",
                "message": "Estas son las clases del grupo:",
                "data": [record],
            }
        )

        self.assertIn("| ID | Grupo | Horas | Fecha | Dictada | Descripción |", output)
        self.assertIn("| 7 | 2A | 2 | 2026-12-07 | Sí | Fracciones |", output)
        self.assertNotIn("{", output)

    def test_read_response_shows_api_data_once_without_llm_narration(self) -> None:
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="list_groups", arguments="{}"),
        )
        tool_call_message = SimpleNamespace(
            tool_calls=[tool_call],
            content=None,
            model_dump=lambda **_: {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "list_groups", "arguments": "{}"},
                    }
                ],
            },
        )
        final_message = SimpleNamespace(
            tool_calls=None,
            content='{"status":"message","message":"He consultado los grupos: 1A, 2A."}',
            model_dump=lambda **_: {
                "role": "assistant",
                "content": '{"status":"message","message":"He consultado los grupos: 1A, 2A."}',
            },
        )
        responses = [
            SimpleNamespace(choices=[SimpleNamespace(message=tool_call_message)]),
            SimpleNamespace(choices=[SimpleNamespace(message=final_message)]),
        ]
        with (
            patch.object(agent, "call_llm", side_effect=responses),
            patch.object(agent, "execute_tool", return_value=["1A", "2A"]),
        ):
            result, pending = agent._run_llm_turn([])

        output = agent._format_response(result)
        self.assertIsNone(pending)
        self.assertEqual(output.count("1A"), 1)
        self.assertEqual(output.count("2A"), 1)
        self.assertNotIn("He consultado", output)

    def test_empty_read_result_does_not_render_an_empty_table(self) -> None:
        result = agent._read_response("list_classes", [])

        self.assertEqual(result["message"], "No hay clases registradas para ese grupo.")
        self.assertIsNone(result["data"])
        self.assertEqual(agent._format_response(result), result["message"])

    def test_confirmation_preview_is_friendly_and_includes_prompt(self) -> None:
        output = agent._format_response(
            {
                "status": "needs_confirmation",
                "action": "create_class",
                "message": "¿Confirma esta operación? Responda sí o no.",
                "preview": {
                    "group": "2A",
                    "hours": 2,
                    "date": "2026-12-07",
                    "class_taught": True,
                    "description": "Fracciones",
                },
            }
        )

        self.assertIn("**Registrar una clase**", output)
        self.assertIn("¿Confirma esta operación?", output)
        self.assertIn("Responda sí o no.", output)
        self.assertIn(
            "| Grupo | Horas | Fecha | Dictada | Descripción |",
            output,
        )
        self.assertIn(
            "| 2A | 2 | 2026-12-07 | Sí | Fracciones |",
            output,
        )
        self.assertNotIn("{", output)

    def test_update_verifies_target_and_previews_changes(self) -> None:
        current = {
            "class_id": 7,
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
            "¿Confirma?",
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
            "¿Confirma?",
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
