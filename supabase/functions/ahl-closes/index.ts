// Deploy as ahl-closes with verify_jwt off: pg_cron calls it without a user session, and
// the handler checks the same Vault secret as closing-lines in x-closing-secret.
import { createHandler } from './handler.mjs';

Deno.serve(createHandler({ env: (name: string) => Deno.env.get(name) }));
