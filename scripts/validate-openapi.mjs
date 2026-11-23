#!/usr/bin/env node
/**
 * 校验 api/openapi.yaml 的结构完整性。
 * 只做静态检查，不校验业务语义。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { load as loadYaml } from 'js-yaml';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SPEC = path.join(ROOT, 'api', 'openapi.yaml');
const HTTP_METHODS = ['get', 'put', 'post', 'delete', 'patch', 'head', 'options', 'trace'];

const errors = [];
const warnings = [];

function resolveRef(doc, ref) {
  if (!ref.startsWith('#/')) return { ok: false, reason: 'external ref' };
  let cur = doc;
  for (const seg of ref.slice(2).split('/')) {
    const key = seg.replace(/~1/g, '/').replace(/~0/g, '~');
    cur = cur?.[key];
    if (cur === undefined) return { ok: false, reason: 'unresolved' };
  }
  return { ok: true, value: cur };
}

function collectRefs(node, acc = new Set()) {
  if (!node || typeof node !== 'object') return acc;
  if (Array.isArray(node)) {
    node.forEach((n) => collectRefs(n, acc));
    return acc;
  }
  for (const [k, v] of Object.entries(node)) {
    if (k === '$ref' && typeof v === 'string') acc.add(v);
    else collectRefs(v, acc);
  }
  return acc;
}

function operations(doc) {
  const out = [];
  for (const [p, item] of Object.entries(doc.paths ?? {})) {
    if (!item || typeof item !== 'object') continue;
    for (const [m, op] of Object.entries(item)) {
      if (HTTP_METHODS.includes(m.toLowerCase())) out.push({ path: p, method: m.toUpperCase(), op, item });
    }
  }
  return out;
}

function checkOperations(doc) {
  const seen = new Map();
  let count = 0;
  for (const { path: p, method, op, item } of operations(doc)) {
    count += 1;
    const label = `${method} ${p}`;

    if (!op.operationId) errors.push(`${label}: 缺少 operationId`);
    else if (seen.has(op.operationId)) {
      errors.push(`${label}: operationId 重复「${op.operationId}」，已被 ${seen.get(op.operationId)} 使用`);
    } else seen.set(op.operationId, label);

    if (!op.responses || Object.keys(op.responses).length === 0) errors.push(`${label}: 缺少 responses`);

    const tplParams = [...p.matchAll(/\{([^}]+)\}/g)].map((m) => m[1]);
    if (tplParams.length) {
      const declared = new Set();
      for (const prm of [...(item.parameters ?? []), ...(op.parameters ?? [])]) {
        if (prm.name) {
          declared.add(prm.name);
        } else if (prm.$ref) {
          const resolved = resolveRef(doc, prm.$ref);
          const name = resolved.ok ? resolved.value?.name : undefined;
          declared.add(name ?? prm.$ref.split('/').pop());
        }
      }
      for (const t of tplParams) {
        if (!declared.has(t)) errors.push(`${label}: 路径参数 {${t}} 未声明`);
      }
    }
  }
  return count;
}

function checkRefs(doc) {
  const refs = collectRefs(doc);
  for (const ref of refs) {
    const r = resolveRef(doc, ref);
    if (!r.ok) errors.push(`$ref ${ref}: ${r.reason}`);
  }
  return refs.size;
}

function checkUnused(doc) {
  const refs = collectRefs(doc);
  const usedSchemas = new Set(
    [...refs].filter((r) => r.startsWith('#/components/schemas/')).map((r) => r.split('/').pop()),
  );
  for (const name of Object.keys(doc.components?.schemas ?? {})) {
    if (!usedSchemas.has(name)) warnings.push(`schema「${name}」未被任何引用使用`);
  }

  const declaredTags = new Set((doc.tags ?? []).map((t) => t.name));
  const usedTags = new Set();
  for (const { op } of operations(doc)) (op.tags ?? []).forEach((t) => usedTags.add(t));
  for (const t of declaredTags) if (!usedTags.has(t)) warnings.push(`tag「${t}」已声明但未使用`);
  for (const t of usedTags) if (!declaredTags.has(t)) warnings.push(`tag「${t}」被使用但未在顶层声明`);
}

function main() {
  if (!fs.existsSync(SPEC)) {
    console.error(`未找到 ${path.relative(ROOT, SPEC)}`);
    return 1;
  }

  const doc = loadYaml(fs.readFileSync(SPEC, 'utf8'));
  if (!doc?.openapi) errors.push('缺少 openapi 字段');
  if (!doc?.paths || Object.keys(doc.paths).length === 0) errors.push('缺少 paths');

  const opCount = checkOperations(doc);
  const refCount = checkRefs(doc);
  checkUnused(doc);

  console.log(`openapi      ${doc.openapi}`);
  console.log(`paths        ${Object.keys(doc.paths ?? {}).length}`);
  console.log(`operations   ${opCount}`);
  console.log(`schemas      ${Object.keys(doc.components?.schemas ?? {}).length}`);
  console.log(`refs         ${refCount}`);

  for (const w of warnings) console.warn(`  warn  ${w}`);
  if (errors.length) {
    for (const e of errors) console.error(`  error ${e}`);
    console.error(`openapi 校验失败：${errors.length} 个错误`);
    return 1;
  }
  console.log('openapi 校验通过');
  return 0;
}

process.exit(main());
