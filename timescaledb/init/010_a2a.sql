-- The A2A server's own database role and schema (docs/A2A_DESIGN.md section 6).
-- It owns its task and deduplication tables and is granted nothing else: no readings, alerts or audit tables.
-- Patient data reaches the A2A server only through the FHIR facade.
-- No password here -- set it out of band:
--   ALTER ROLE glucopulse_a2a PASSWORD '...';
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'glucopulse_a2a') THEN
        CREATE ROLE glucopulse_a2a LOGIN;
    END IF;
END
$$;

CREATE SCHEMA IF NOT EXISTS a2a AUTHORIZATION glucopulse_a2a;
ALTER ROLE glucopulse_a2a SET search_path = a2a;
