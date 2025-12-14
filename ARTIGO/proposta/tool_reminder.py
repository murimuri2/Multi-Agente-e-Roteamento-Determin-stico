# FIX: Removida a importação 'tool'
import sqlite3
import json

class ToolReminder:
    def __init__(self, db_name='reminders.db'):
        self.db_name = db_name
        self.conn = sqlite3.connect(self.db_name)
        self.cursor = self.conn.cursor()

    # FIX: Removido o decorador @tool("Adicionar lembrete")
    def add_reminder(self, data_str: str) -> str:
        """
        Adiciona um lembrete ao banco de dados.
        A entrada deve ser um JSON string com 'description' e 'date_time'.
        Exemplo: '{"description": "Tomar remédio", "date_time": "2025-03-04 08:00"}'
        """
        try:
            data = json.loads(data_str)
            description = data.get("description")
            date_time = data.get("date_time")

            if not description or not date_time:
                return "Erro: 'description' e 'date_time' são obrigatórios."

            self.cursor.execute(
                "INSERT INTO reminders (description, date) VALUES (?, ?)",
                (description, date_time)
            )
            self.conn.commit()
            return "Lembrete adicionado com sucesso!"
        except json.JSONDecodeError:
            return "Erro: Formato de entrada inválido. Deve ser um JSON."
        except Exception as e:
            return f"Erro ao adicionar lembrete: {e}"

    # FIX: Removido o decorador @tool("Listar lembretes")
    def list_reminders(self) -> str:
        """Lista todos os lembretes do banco de dados."""
        try:
            self.cursor.execute("SELECT * FROM reminders")
            reminders = self.cursor.fetchall()
            if not reminders:
                return "Nenhum lembrete encontrado."
            
            # Formata a saída para ser mais legível
            formatted_reminders = ["Lembretes:"]
            for rem in reminders:
                formatted_reminders.append(f"- ID {rem[0]}: {rem[1]} em {rem[2]}")
            return "\n".join(formatted_reminders)
        except Exception as e:
            return f"Erro ao listar lembretes: {e}"

    # FIX: Removido o decorador @tool("Remover lembrete")
    def remove_reminder(self, data_str: str) -> str:
        """
        Remove um lembrete do banco de dados.
        A entrada pode ser um ID (inteiro) ou um JSON com 'description'.
        Exemplo: '{"description": "Tomar remédio"}' ou '1'
        """
        try:
            # Tenta converter para int, se for um ID
            try:
                reminder_id = int(data_str)
                self.cursor.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
            except ValueError:
                # Se não for ID, trata como JSON
                data = json.loads(data_str)
                description = data.get("description")
                if not description:
                    return "Erro: 'description' é obrigatório para remover por nome."
                
                self.cursor.execute("DELETE FROM reminders WHERE description = ?", (description,))

            self.conn.commit()
            
            if self.cursor.rowcount > 0:
                return "Lembrete removido com sucesso!"
            else:
                return "Nenhum lembrete correspondente encontrado para remover."
                
        except json.JSONDecodeError:
            return "Erro: Formato de entrada inválido."
        except Exception as e:
            return f"Erro ao remover lembrete: {e}"

    def __del__(self):
        """Fecha a conexão com o banco de dados quando o objeto é destruído."""
        if self.conn:
            self.conn.close()