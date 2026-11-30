-- Vroomcheck: one-time setup for the new Snowflake account (QXHPBWF-CI32323)
-- Run in a Snowsight worksheet, top to bottom (Run All), with the role set to ACCOUNTADMIN.
-- It recreates the names the project already uses, so only SNOWFLAKE_ACCOUNT in .env changes.

USE ROLE ACCOUNTADMIN;

-- Compute: X-Small, stops after 60 seconds idle, restarts on its own when queried
CREATE WAREHOUSE IF NOT EXISTS VROOMCHECK_WH
  WAREHOUSE_SIZE = XSMALL
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

-- Database and the role the pipeline runs as
CREATE DATABASE IF NOT EXISTS VROOMCHECK;
CREATE ROLE IF NOT EXISTS TRANSFORMER;
GRANT USAGE ON WAREHOUSE VROOMCHECK_WH TO ROLE TRANSFORMER;
GRANT OWNERSHIP ON DATABASE VROOMCHECK TO ROLE TRANSFORMER COPY CURRENT GRANTS;
GRANT ROLE TRANSFORMER TO ROLE SYSADMIN;

-- Service user for the pipeline, dbt and the dashboard: key-pair login, no password.
-- This is the PUBLIC key from ~/.ssh/snowflake/rsa_key.pub (safe to share).
CREATE USER IF NOT EXISTS VROOMCHECK_DBT
  TYPE = SERVICE
  DEFAULT_ROLE = TRANSFORMER
  DEFAULT_WAREHOUSE = VROOMCHECK_WH
  RSA_PUBLIC_KEY = 'MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAupi7BkcvWsqErD/uc8z6+lqbSvdi0ROzybjfKpi3Kj3nkHlv2empPgkww2ebR/ocYh6cy+3IBKfajL0WcX+afLa2qkSK0iv3iLkHmi/49JVLk7nerEFyGOqWU17/gVMrqAp+zBP9C6zK11be+nBKIvKxwjR9wufxlBymfVom7KDwwd1R8AkbiIJuWDkIU0SV0YT/Nt2I7mjFEs/irNLiVnFMPYSBa33/T5PTfpIg7z6/ZMX4L4ee0OOd++AVuBhcEukfyAFEb3RHgg167Niy1NAl1K7VRT35HofFm3NfjfZCyxqsW5RnVE7E7NtJRreSYbN8kaXEX59tWz1ByaD/bwIDAQAB';
GRANT ROLE TRANSFORMER TO USER VROOMCHECK_DBT;

-- Let your own Snowsight login use the project role, so you can see the tables
SET me = CURRENT_USER();
GRANT ROLE TRANSFORMER TO USER IDENTIFIER($me);

-- The raw loader expects the RAW schema to exist; create it as the project role so it owns it
USE ROLE TRANSFORMER;
CREATE SCHEMA IF NOT EXISTS VROOMCHECK.RAW;
USE ROLE ACCOUNTADMIN;

-- Check: should list VROOMCHECK_WH (X-Small, auto_suspend 60) and the VROOMCHECK_DBT user
SHOW WAREHOUSES LIKE 'VROOMCHECK_WH';
SHOW USERS LIKE 'VROOMCHECK_DBT';
