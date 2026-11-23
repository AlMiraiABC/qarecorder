#!/usr/bin/env node
/**
 * 校验 infra/migrations 下的 SQL 文件：
 * 1. 文件名连续（001、002……）
 * 2. 每份文件可被 PostgreSQL 语法解析
 * 3. 事务块配对（BEGIN / COMMIT）
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from 'pgsql-ast-parser';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIR = path.join(ROOT, 'infra', 'migrations');

const errors = [];
const warnings = [];

function main() {
  if (!fs.existsSync(DIR)) {
    console.error(`未找到 ${path.relative(ROOT, DIR)}`);
    return 1;
  }

  const files = fs
    .readdirSync(DIR)
    .filter((f) => f.endsWith('.sql'))
    .sort();

  if (files.length === 0) {
    console.error('没有找到任何迁移文件');
    return 1;
  }

  files.forEach((file, idx) => {
    const expected = String(idx + 1).padStart(3, '0');
    if (!file.startsWith(expected)) {
      warnings.push(`${file}: 期望序号前缀 ${expected}`);
    }
  });

  let totalStatements = 0;
  for (const file of files) {
    const sql = fs.readFileSync(path.join(DIR, file), 'utf8');
    try {
      const ast = parse(sql);
      totalStatements += ast.length;

      const types = ast.map((s) => s.type);
      const begins = types.filter((t) => t === 'begin').length;
      const commits = types.filter((t) => t === 'commit').length;
      if (begins !== commits) {
        errors.push(`${file}: BEGIN(${begins}) 与 COMMIT(${commits}) 数量不一致`);
      }

      const creates = types.filter((t) => t === 'create table').length;
      const alters = types.filter((t) => t === 'alter table').length;
      const indexes = types.filter((t) => t === 'create index').length;
      console.log(
        `${file}  ${String(ast.length).padStart(2)} 条  table+${creates} alter+${alters} index+${indexes}`,
      );
    } catch (e) {
      errors.push(`${file}: 语法错误 — ${e.message}`);
    }
  }

  console.log(`共 ${files.length} 份迁移，${totalStatements} 条语句`);

  for (const w of warnings) console.warn(`  warn  ${w}`);
  if (errors.length) {
    for (const e of errors) console.error(`  error ${e}`);
    console.error(`SQL 校验失败：${errors.length} 个错误`);
    return 1;
  }
  console.log('SQL 校验通过');
  return 0;
}

process.exit(main());
