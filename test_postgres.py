from langgraph.store.postgres import PostgresStore

DB_URI = "postgresql://postgres:postgres@localhost:5442/chatbot"

store = PostgresStore.from_conn_string(DB_URI)

print(store)
print(type(store))