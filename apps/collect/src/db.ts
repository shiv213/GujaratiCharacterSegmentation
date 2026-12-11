import pg from "pg";
import type { Sample } from "./schema.ts";

export type Pool = pg.Pool;

export function makePool(url = process.env.DATABASE_URL): pg.Pool {
  if (!url) throw new Error("DATABASE_URL is not set");
  const local = /@(localhost|127\.0\.0\.1|\[::1\])[:/]/.test(url) || url.includes(".railway.internal");
  return new pg.Pool({
    connectionString: url,
    max: Number(process.env.PG_POOL_MAX ?? 8),
    ssl: local || process.env.PGSSL === "disable" ? undefined : { rejectUnauthorized: false },
  });
}

// Append-only list of migrations; applied in order inside a transaction on startup.
const MIGRATIONS: string[] = [
  `CREATE TABLE writers (
     writer_id   uuid PRIMARY KEY,
     first_seen  timestamptz NOT NULL DEFAULT now(),
     last_seen   timestamptz NOT NULL DEFAULT now(),
     profile     jsonb NOT NULL DEFAULT '{}'::jsonb
   );
   CREATE TABLE samples (
     id            uuid PRIMARY KEY,
     writer_id     uuid NOT NULL,
     session_id    uuid,
     kind          text NOT NULL DEFAULT 'char',
     label         text NOT NULL,
     tier          smallint,
     prompt_id     text,
     pointer_type  text NOT NULL,
     source        text NOT NULL DEFAULT 'web',
     n_strokes     integer NOT NULL,
     n_points      integer NOT NULL,
     data          jsonb NOT NULL,
     created_at    timestamptz NOT NULL,
     received_at   timestamptz NOT NULL DEFAULT now(),
     is_test       boolean NOT NULL DEFAULT false
   );
   CREATE INDEX samples_label_idx ON samples (label) WHERE NOT is_test;
   CREATE INDEX samples_writer_idx ON samples (writer_id);
   CREATE INDEX samples_received_idx ON samples (received_at, id);`,
];

export async function migrate(pool: pg.Pool): Promise<number> {
  const client = await pool.connect();
  try {
    await client.query("SELECT pg_advisory_lock(727001)");
    await client.query(
      "CREATE TABLE IF NOT EXISTS schema_migrations (version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())",
    );
    const { rows } = await client.query("SELECT coalesce(max(version), 0) AS v FROM schema_migrations");
    const current = Number(rows[0].v);
    for (let v = current + 1; v <= MIGRATIONS.length; v++) {
      await client.query("BEGIN");
      try {
        await client.query(MIGRATIONS[v - 1]);
        await client.query("INSERT INTO schema_migrations (version) VALUES ($1)", [v]);
        await client.query("COMMIT");
      } catch (e) {
        await client.query("ROLLBACK");
        throw e;
      }
    }
    return MIGRATIONS.length;
  } finally {
    await client.query("SELECT pg_advisory_unlock(727001)").catch(() => {});
    client.release();
  }
}

/** Insert samples idempotently (retries are safe). Returns ids newly inserted. */
export async function insertSamples(pool: pg.Pool, samples: Sample[], tierOf: (label: string) => number | null): Promise<string[]> {
  if (!samples.length) return [];
  const client = await pool.connect();
  try {
    await client.query("BEGIN");
    const writers = [...new Set(samples.map((s) => s.writer_id))];
    await client.query(
      `INSERT INTO writers (writer_id) SELECT unnest($1::uuid[])
       ON CONFLICT (writer_id) DO UPDATE SET last_seen = now()`,
      [writers],
    );
    const inserted: string[] = [];
    for (const s of samples) {
      const nPoints = s.strokes.reduce((a, st) => a + st.length, 0);
      const r = await client.query(
        `INSERT INTO samples (id, writer_id, session_id, kind, label, tier, prompt_id, pointer_type, source,
                              n_strokes, n_points, data, created_at, is_test)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
         ON CONFLICT (id) DO NOTHING RETURNING id`,
        [s.id, s.writer_id, s.session_id, s.kind, s.label, tierOf(s.label), s.prompt_id, s.pointer_type, s.source,
         s.strokes.length, nPoints, JSON.stringify(s), s.created_at, s.is_test],
      );
      if (r.rowCount) inserted.push(s.id);
    }
    await client.query("COMMIT");
    return inserted;
  } catch (e) {
    await client.query("ROLLBACK").catch(() => {});
    throw e;
  } finally {
    client.release();
  }
}

export async function upsertProfile(pool: pg.Pool, writerId: string, profile: Record<string, string>): Promise<void> {
  await pool.query(
    `INSERT INTO writers (writer_id, profile) VALUES ($1, $2::jsonb)
     ON CONFLICT (writer_id) DO UPDATE SET profile = writers.profile || EXCLUDED.profile, last_seen = now()`,
    [writerId, JSON.stringify(profile)],
  );
}

export async function labelCounts(pool: pg.Pool): Promise<Map<string, number>> {
  const { rows } = await pool.query("SELECT label, count(*)::int AS n FROM samples WHERE NOT is_test GROUP BY label");
  return new Map(rows.map((r) => [r.label as string, r.n as number]));
}

export async function writerInfo(pool: pg.Pool, writerId: string): Promise<{ count: number; recent: string[] }> {
  const { rows } = await pool.query(
    "SELECT label FROM samples WHERE writer_id = $1 ORDER BY received_at DESC LIMIT 12",
    [writerId],
  );
  const c = await pool.query("SELECT count(*)::int AS n FROM samples WHERE writer_id = $1", [writerId]);
  return { count: c.rows[0].n, recent: rows.map((r) => r.label) };
}

export async function totals(pool: pg.Pool): Promise<{ samples: number; writers: number; test_samples: number }> {
  const { rows } = await pool.query(
    `SELECT count(*) FILTER (WHERE NOT is_test)::int AS samples,
            count(DISTINCT writer_id) FILTER (WHERE NOT is_test)::int AS writers,
            count(*) FILTER (WHERE is_test)::int AS test_samples
       FROM samples`,
  );
  return rows[0];
}

/** Keyset-paginated export. Yields rows of {sample, profile, received_at}. */
export async function* exportRows(
  pool: pg.Pool,
  opts: { includeTest: boolean; since?: string; pageSize?: number },
): AsyncGenerator<Record<string, unknown>> {
  const page = opts.pageSize ?? 500;
  let cursorTs: string = opts.since ?? "-infinity";
  let cursorId = "00000000-0000-0000-0000-000000000000";
  for (;;) {
    const { rows } = await pool.query(
      `SELECT s.data, s.received_at, s.received_at::text AS rcv, s.id, s.tier, s.is_test, w.profile
         FROM samples s LEFT JOIN writers w USING (writer_id)
        WHERE (s.received_at, s.id) > ($1::timestamptz, $2::uuid)
          AND ($3 OR NOT s.is_test)
        ORDER BY s.received_at, s.id
        LIMIT $4`,
      [cursorTs, cursorId, opts.includeTest, page],
    );
    for (const r of rows) {
      yield { ...r.data, tier: r.tier, is_test: r.is_test, received_at: r.received_at.toISOString(), writer_profile: r.profile ?? {} };
    }
    if (rows.length < page) return;
    const last = rows[rows.length - 1];
    cursorTs = last.rcv; // full microsecond precision
    cursorId = last.id;
  }
}
