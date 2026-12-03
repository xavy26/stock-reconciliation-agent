-- PostgreSQL role for the agent's MCP server: read everything, write proposals only.
-- Run as a privileged user:  psql -v agent_password="'choose-a-password'" -f sql/agent_role.sql
CREATE ROLE agent_ro LOGIN PASSWORD :agent_password;
GRANT USAGE ON SCHEMA public TO agent_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent_ro;
GRANT INSERT ON proposals TO agent_ro;
GRANT USAGE ON SEQUENCE proposals_id_seq TO agent_ro;
-- Deliberately no UPDATE or DELETE anywhere, and no INSERT on stock_ledger or basic_stock.
