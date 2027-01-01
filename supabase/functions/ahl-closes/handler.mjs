// Closing prices for every AHL game. closing-lines prices only games someone bet or we
// picked; the AHL has no picks, so this records the whole slate instead. Kept separate so
// an AHL fault can never cost a tracked bet or published pick its close.
//
// Called by pg_cron every 5 minutes (supabase/ahl_closes_schedule.sql). The event list is
// free; when games start within 6 minutes, one request prices all of them (ten named books
// bill as one region x 3 markets: at most 3 credits however many start together). Each game's payload is stored
// once in public.odds_snapshots, where scripts/ahl/lines.py reads it. A paid request is
// refused when it could take the shared balance below CLOSING_LINES_RESERVE (minimum 2000).

const SPORT = 'icehockey_ahl';
const ODDS = `https://api.the-odds-api.com/v4/sports/${SPORT}`;
const WINDOW_MS = 6 * 60e3;
const MARKETS = ['h2h', 'spreads', 'totals'];
// Same list as BOOKS in scripts/ahl/refresh.py; Pinnacle is a reference only.
export const BOOKS = ['espnbet', 'ballybet', 'betparx', 'betrivers', 'betwhale', 'pinnacle',
  'draftkings', 'fanduel', 'betmgm', 'williamhill_us'];
const COST = 3;
export const CREDIT_FLOOR = 2000;

class Failure extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
const iso = ms => new Date(ms).toISOString().replace(/\.\d{3}Z$/, 'Z');
const numeric = v => v != null && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null;

export function createHandler({ fetchImpl = fetch, now = () => Date.now(), env = () => undefined } = {}) {
  async function capture(db) {
    const t = now();
    const apiKey = env('ODDS_API_KEY') || await db('rpc/live_odds_key', { method: 'POST', body: '{}' });
    if (!apiKey) throw new Failure(503, 'No Odds API key is configured.');
    async function odds(path, params) {
      let res;
      try { res = await fetchImpl(`${ODDS}/${path}?${new URLSearchParams({ ...params, dateFormat: 'iso', apiKey })}`); }
      catch { throw new Failure(502, 'The odds service could not be reached.'); }   // never echo the URL: it has the key
      if (!res.ok) throw new Failure(502, `The odds service returned HTTP ${res.status}.`);
      const body = await res.json();
      if (!Array.isArray(body)) throw new Failure(502, 'The odds service returned an unexpected format.');
      return { body, left: numeric(res.headers.get('x-requests-remaining')), cost: numeric(res.headers.get('x-requests-last')) };
    }
    const closing = e => { const ms = Date.parse(e.commence_time) - t; return ms > 0 && ms <= WINDOW_MS; };

    const listed = await odds('events', { commenceTimeFrom: iso(t), commenceTimeTo: iso(t + WINDOW_MS) });
    const due = listed.body.filter(closing).map(e => e.id).filter(id => /^[0-9a-z]+$/i.test(id));
    const out = { starting: due.length, saved: 0, credits_used: 0, credits_left: listed.left };
    if (!due.length) return out;
    const done = new Set((await db(`odds_snapshots?select=event_id&sport_key=eq.${SPORT}&source=eq.live&event_id=in.(${due.join(',')})`))
      .map(r => r.event_id));
    const wanted = due.filter(id => !done.has(id));
    if (!wanted.length) return out;
    const reserve = Math.max(CREDIT_FLOOR, numeric(env('CLOSING_LINES_RESERVE')) ?? CREDIT_FLOOR);
    if (listed.left == null || listed.left - COST < reserve) {
      throw new Failure(429, `Paused: ${listed.left ?? 'unknown'} credits left; the reserve is ${reserve}.`);
    }
    const priced = await odds('odds', { bookmakers: BOOKS.join(','), markets: MARKETS.join(','), oddsFormat: 'american', eventIds: wanted.join(',') });
    out.credits_used = priced.cost ?? 0;
    out.credits_left = priced.left;
    const rows = priced.body.filter(e => wanted.includes(e.id) && closing(e) && e.bookmakers?.length)
      .map((e, i) => ({ source: 'live', sport_key: SPORT, event_id: e.id, snapshot_at: iso(t), markets: MARKETS,
        credits_used: i ? 0 : out.credits_used, payload: e }));
    if (rows.length) await db('odds_snapshots', { method: 'POST', headers: { Prefer: 'return=minimal' }, body: JSON.stringify(rows) });
    out.saved = rows.length;
    return out;
  }

  return async function handle(req) {
    const reply = (status, body) => new Response(JSON.stringify(body),
      { status, headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' } });
    if (req.method !== 'POST') return reply(405, { error: 'POST required' });
    const base = env('SUPABASE_URL'), service = env('SUPABASE_SERVICE_ROLE_KEY');
    if (!base || !service) return reply(503, { error: 'Server connection is not configured.' });
    async function db(path, init = {}) {
      const res = await fetchImpl(`${base}/rest/v1/${path}`, { ...init,
        headers: { apikey: service, Authorization: `Bearer ${service}`, 'Content-Type': 'application/json', ...(init.headers || {}) } });
      if (!res.ok) throw new Failure(502, `Database request failed (HTTP ${res.status}).`);
      const text = await res.text();
      return text ? JSON.parse(text) : null;
    }
    try {
      const secret = req.headers.get('x-closing-secret') || '';
      if (!secret || await db('rpc/closing_lines_secret_ok', { method: 'POST', body: JSON.stringify({ candidate: secret }) }) !== true) {
        return reply(401, { error: 'Unauthorized' });
      }
      return reply(200, await capture(db));
    } catch (error) {
      return error instanceof Failure ? reply(error.status, { error: error.message }) : reply(500, { error: 'AHL closes failed.' });
    }
  };
}
