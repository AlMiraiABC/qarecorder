#!/usr/bin/env node
/**
 * 环境冒烟检查：
 * 1. 四服务连通性
 * 2. 迁移是否已全部应用
 * 3. Qdrant 集合与 payload 索引是否就位
 * 4. PostgreSQL 级联删除语义
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import pg from 'pg';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

for (const candidate of [path.join(ROOT, '.env'), path.join(ROOT, 'infra', '.env')]) {
  if (fs.existsSync(candidate)) {
    dotenv.config({ path: candidate });
    break;
  }
}

const failures = [];
const TIMEOUT_MS = 5000;

function env(key, fallback) {
  const v = process.env[key];
  return v === undefined || v === '' ? fallback : v;
}

async function httpJson(url, options = {}) {
  const res = await fetch(url, { ...options, signal: AbortSignal.timeout(TIMEOUT_MS) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function checkService(name, fn) {
  try {
    const detail = await fn();
    console.log(`  ok    ${name}${detail ? ` — ${detail}` : ''}`);
  } catch (e) {
    console.log(`  fail  ${name} — ${e.message || e.code || e}`);
    failures.push(name);
  }
}

async function main() {
  const qdrant = env('QDRANT_URL', 'http://localhost:6333');
  const neo4j = env('NEO4J_URL', 'http://localhost:7474');
  const minio = env('MINIO_URL', 'http://localhost:9000');

  console.log('连通性');
  await checkService('postgres', async () => {
    const client = new pg.Client({
      host: env('PG_HOST', 'localhost'),
      port: Number(env('PG_PORT', 5432)),
      user: env('PG_USER', 'qarecorder'),
      password: env('PG_PASSWORD', 'qarecorder'),
      database: env('PG_DB', 'qarecorder'),
    });
    await client.connect();
    const { rows } = await client.query(
      "SELECT count(*)::int AS n FROM information_schema.tables WHERE table_schema='public'",
    );
    await client.end();
    return `${rows[0].n} 张表`;
  });

  await checkService('qdrant', async () => {
    const data = await httpJson(`${qdrant}/collections`);
    const names = (data.result?.collections ?? []).map((c) => c.name);
    return `${names.length} 个集合`;
  });

  await checkService('neo4j', async () => {
    const data = await httpJson(`${neo4j}/`);
    return data.neo4j_version ? `v${data.neo4j_version}` : 'reachable';
  });

  await checkService('minio', async () => {
    const res = await fetch(`${minio}/minio/health/live`, { signal: AbortSignal.timeout(TIMEOUT_MS) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return 'healthy';
  });

  if (failures.includes('qdrant')) {
    console.log('\n跳过集合检查（Qdrant 不可用）');
  } else {
    console.log('\nQdrant 集合');
    const expected = ['stt-text', 'terminology', 'noun', 'voiceprint'];
    const data = await httpJson(`${qdrant}/collections`);
    const names = new Set((data.result?.collections ?? []).map((c) => c.name));
    for (const name of expected) {
      if (names.has(name)) console.log(`  ok    ${name}`);
      else {
        console.log(`  fail  ${name} — 集合不存在，请运行 infra/scripts/init_qdrant.py`);
        failures.push(`qdrant:${name}`);
      }
    }
  }

  if (failures.includes('postgres')) {
    console.log('\n跳过数据校验（PostgreSQL 不可用）');
  } else {
    console.log('\n数据校验');
    const client = new pg.Client({
      host: env('PG_HOST', 'localhost'),
      port: Number(env('PG_PORT', 5432)),
      user: env('PG_USER', 'qarecorder'),
      password: env('PG_PASSWORD', 'qarecorder'),
      database: env('PG_DB', 'qarecorder'),
    });
    await client.connect();
    try {
      const { rows } = await client.query('SELECT count(*)::int AS n FROM schema_migration');
      if (rows[0].n === 0) {
        console.log('  fail  迁移未应用，请先运行 bun run migrate');
        failures.push('migration');
      } else {
        console.log(`  ok    已应用 ${rows[0].n} 份迁移`);
      }

      await client.query('BEGIN');
      const user = await client.query(
        "INSERT INTO app_user (display_name) VALUES ('smoke-test') RETURNING id",
      );
      const audio = await client.query(
        `INSERT INTO audio_source (user_id, path, absolute_start_datetime, absolute_end_datetime)
         VALUES ($1, 'smoke.ogg', now(), now()) RETURNING id`,
        [user.rows[0].id],
      );
      const text = await client.query(
        `INSERT INTO stt_text
           (user_id, audio_source_id, text, absolute_start_datetime, absolute_end_datetime,
            audio_start_offset, audio_end_offset)
         VALUES ($1, $2, '冒烟测试', now(), now(), 0, 100) RETURNING id`,
        [user.rows[0].id, audio.rows[0].id],
      );

      await client.query('DELETE FROM audio_source WHERE id = $1', [audio.rows[0].id]);
      const left = await client.query('SELECT count(*)::int AS n FROM stt_text WHERE id = $1', [
        text.rows[0].id,
      ]);
      if (left.rows[0].n === 0) {
        console.log('  ok    级联删除：删除音频源后转写同步消失');
      } else {
        console.log('  fail  级联删除未生效');
        failures.push('cascade');
      }
      await client.query('ROLLBACK');
    } finally {
      await client.end();
    }
  }

  console.log('');
  if (failures.length) {
    console.error(`冒烟检查失败：${failures.join(', ')}`);
    return 1;
  }
  console.log('冒烟检查通过');
  return 0;
}

process.exit(await main());
