// ahl-closes: one paid request per start time, no duplicates, and the credit floor.
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

(async () => {
  const H = await import(pathToFileURL(path.join(__dirname, '../supabase/functions/ahl-closes/handler.mjs')).href);
  const NOW = Date.parse('2027-01-02T23:55:03Z');
  const game = (id, start) => ({ id, commence_time: start, bookmakers: [{ key: 'espnbet', markets: [] }] });
  const soon = [game('g1', '2027-01-03T00:00:00Z'), game('g2', '2027-01-03T00:00:00Z')];
  const python = require('node:fs').readFileSync(path.join(__dirname, '../scripts/ahl/refresh.py'), 'utf8');
  for (const book of H.BOOKS) assert(python.includes(`'${book}'`), `${book} is also in the refresh`);
  assert(H.BOOKS.length <= 10, 'an eleventh book would double the cost');
  function harness({ events = soon, saved = [], left = 15000, secret = true, fail = false }) {
    const calls = { paid: [], rows: [] };
    const json = (body, headers = {}) => new Response(JSON.stringify(body), { headers });
    const fetchImpl = async (url, init = {}) => {
      if (url.includes('closing_lines_secret_ok')) return json(secret);
      if (url.includes('live_odds_key')) return json('test-key');
      if (url.includes('odds_snapshots?')) return json(saved.map(event_id => ({ event_id })));
      if (url.endsWith('/odds_snapshots')) { calls.rows.push(...JSON.parse(init.body)); return new Response(null, { status: 201 }); }
      if (url.includes('/events?')) { if (fail) throw new Error(url); return json(events, { 'x-requests-remaining': String(left) }); }
      const ids = new URL(url).searchParams.get('eventIds').split(',');
      calls.paid.push(ids);
      return json(events.filter(e => ids.includes(e.id)), { 'x-requests-remaining': String(left - 3), 'x-requests-last': '3' });
    };
    const handle = H.createHandler({ fetchImpl, now: () => NOW, env: n => ({ SUPABASE_URL: 'https://db.example', SUPABASE_SERVICE_ROLE_KEY: 's' })[n] });
    return { calls, post: async () => { const r = await handle(new Request('https://fn.example', { method: 'POST', headers: { 'x-closing-secret': 'x' }, body: '{}' })); return [r.status, await r.json()]; } };
  }

  { const { calls, post } = harness({});
    assert.deepEqual(await post(), [200, { starting: 2, saved: 2, credits_used: 3, credits_left: 14997 }]);
    assert.deepEqual(calls.paid, [['g1', 'g2']], 'games starting together share one request');
    assert.deepEqual(calls.rows.map(r => [r.event_id, r.credits_used, r.source]), [['g1', 3, 'live'], ['g2', 0, 'live']]); }
  { const { calls, post } = harness({ saved: ['g1'] });
    assert.equal((await post())[1].saved, 1);
    assert.deepEqual(calls.paid, [['g2']], 'a game already saved is not bought again'); }
  { const { calls, post } = harness({ saved: ['g1', 'g2'] });
    await post(); assert.equal(calls.paid.length, 0); }
  { const { calls, post } = harness({ events: [game('g1', '2027-01-02T23:55:00Z'), game('g2', '2027-01-03T00:30:00Z')] });
    assert.equal((await post())[1].starting, 0, 'started and later games are not closes');
    assert.equal(calls.paid.length, 0); }
  { const { calls, post } = harness({ left: 2002 });
    assert.equal((await post())[0], 429); assert.equal(calls.paid.length, 0); }
  { const { calls, post } = harness({ secret: false });
    assert.equal((await post())[0], 401); assert.equal(calls.paid.length, 0); }
  { const [status, body] = await harness({ fail: true }).post();
    assert.equal(status, 502); assert(!JSON.stringify(body).includes('test-key')); }
  console.log('ahl_closes: all checks passed');
})().catch(error => { console.error(error); process.exit(1); });
