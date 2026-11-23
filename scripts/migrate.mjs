#!/usr/bin/env node
/**
 * 按序执行 infra/migrations 下的迁移，已执行过的跳过。
 * 迁移文件自带 BEGIN/COMMIT，这里剥掉后包一层事务，把执行记录一并提交。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import pg from 'pg';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIR = path.join(ROOT, 'infra', 'migrations');

for (const candidate of [path.join(ROOT, '.env'), path.join(ROOT, 'infra', '.env')]) {
  if (fs.existsSync(candidate)) {
    dotenv.config({ path: candidate });
    break;
  }
}

function connectionConfig() {
  return {
    host: process.env.PG_HOST ?? 'localhost',
    port: Number(process.env.PG_PORT ?? 5432),
    user: process.env.PG_USER ?? 'qarecorder',
    password: process.env.PG_PASSWORD ?? 'qarecorder',
    database: process.env.PG_DB ?? 'qarecorder',
  };
}

function stripTransaction(sql) {
  return sql
    .replace(/^\s*BEGIN\s*;\s*/i, '')
    .replace(/\s*COMMIT\s*;\s*$/i, '')
    .trim();
}

async function main() {
  const client = new pg.Client(connectionConfig());
  try {
    await client.connect();
  } catch (e) {
    console.error(`无法连接 PostgreSQL：${e.message || e.code || e}`);
    console.error('请先启动 infra/docker-compose.yml，或检查 .env 中的 PG_* 配置。');
    return 1;
  }

  try {
    await client.query(`
      CREATE TABLE IF NOT EXISTS schema_migration (
        version    TEXT PRIMARY KEY,
        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
      )
    `);

    const applied = new Set(
      (await client.query('SELECT version FROM schema_migration')).rows.map((r) => r.version),
    );

    const files = fs
      .readdirSync(DIR)
      .filter((f) => f.endsWith('.sql'))
      .sort();

    let ran = 0;
    for (const file of files) {
      if (applied.has(file)) {
        console.log(`skip   ${file}`);
        continue;
      }

      const body = stripTransaction(fs.readFileSync(path.join(DIR, file), 'utf8'));
      await client.query('BEGIN');
      try {
        await client.query(body);
        await client.query('INSERT INTO schema_migration (version) VALUES ($1)', [file]);
        await client.query('COMMIT');
        console.log(`apply  ${file}`);
        ran += 1;
      } catch (e) {
        await client.query('ROLLBACK');
        console.error(`fail   ${file}\n       ${e.message}`);
        return 1;
      }
    }

    console.log(ran === 0 ? '数据库已是最新' : `已应用 ${ran} 份迁移`);
    return 0;
  } finally {
    await client.end();
  }
}

process.exit(await main());
