import lancedb
import datetime
import os

class DBManager:
    def __init__(self, db_path="data/lancedb_data"):
        self.db_path = db_path
        self.db = lancedb.connect(self.db_path)
        self.table_name = "chat_history"
        
        if self.table_name not in self.db.table_names():
            # Create table with initial schema
            self.db.create_table(self.table_name, data=[
                {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "role": "system",
                    "content": "Database initialized",
                    "model": "None"
                }
            ])
            
    def log_interaction(self, role, content, model_name):
        table = self.db.open_table(self.table_name)
        table.add([{
            "timestamp": datetime.datetime.now().isoformat(),
            "role": role,
            "content": content,
            "model": model_name
        }])

    def get_history(self, limit=10):
        table = self.db.open_table(self.table_name)
        # LanceDB returns Arrow/Pandas. tail(limit) gives last N rows.
        # Ensure we return valid list
        df = table.to_pandas().tail(limit)
        return df

if __name__ == "__main__":
    # Quick test
    db_manager = DBManager()
    db_manager.log_interaction("user", "Hello LanceDB!", "Mistral-Nemo")
    print(db_manager.get_history())
