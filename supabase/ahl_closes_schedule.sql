-- pg_cron schedule for the ahl-closes Edge Function (closing prices for every AHL game).
-- Run as postgres after supabase/closing_lines_schedule.sql, whose Vault secret
-- closing_lines_secret it shares, and after deploying supabase/functions/ahl-closes
-- (verify_jwt off). Hours are UTC and cover 9 a.m. to midnight Eastern all season.
-- To stop: select cron.unschedule('ahl-closes');
select cron.schedule('ahl-closes', '*/5 0-5,13-23 * * *', $job$
  select net.http_post(
    url := 'https://fzjonxpzsrbdhbujbhsn.supabase.co/functions/v1/ahl-closes',
    headers := jsonb_build_object('Content-Type', 'application/json',
      'x-closing-secret', (select decrypted_secret from vault.decrypted_secrets where name = 'closing_lines_secret')),
    body := '{}'::jsonb,
    timeout_milliseconds := 30000);
$job$);
