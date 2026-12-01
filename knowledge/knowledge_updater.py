"""Enterprise knowledge extraction, consistency decisions, temporal updates and retrieval views."""
import copy
import datetime
import hashlib
import json
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from utils.config_loader import Settings
from utils.utils import stable_company_id
from .prompts import EXTRACT, RELATE
from .vector_db_manager import VectorDBManager



# Serialization and model calls
def sha(value):
    payload = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)

def redact(value):
    result = str(value)
    for key, secret in os.environ.items():
        if secret and (key.endswith('API_KEY') or key.endswith('TOKEN')):
            result = result.replace(secret, '[REDACTED]')
    return result[:1800]

class JSONModelClient:
    """OpenAI-compatible JSON calls with bounded technical retries and trace records."""

    def __init__(self, settings=None):
        self.settings = settings or Settings.from_env()
        self.abort = threading.Event()

    def chat(self, system, payload, max_tokens, validate, attempts=2):
        if self.abort.is_set():
            raise RuntimeError('API channel stopped after credential/quota failure')
        from openai import OpenAI
        key = os.getenv('DEEPSEEK_API_KEY')
        if not key:
            raise ValueError('Set DEEPSEEK_API_KEY in .env before calling the model')
        client = OpenAI(api_key=key, base_url=self.settings.api_base, timeout=180, max_retries=0)
        records, error = ([], None)
        for number in range(attempts):
            start = time.monotonic()
            record = {'attempt': number + 1, 'started_utc': utc()}
            try:
                feedback = '' if error is None else '\n上次技术校验失败：' + error + '。请修复结构或引用，不补造事实。'
                response = client.chat.completions.create(model=self.settings.model, temperature=0, max_tokens=max_tokens, messages=[{'role': 'system', 'content': system + feedback}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}], response_format={'type': 'json_object'})
                raw = response.choices[0].message.content or ''
                record.update({'model': response.model, 'request_id': response.id, 'usage': response.usage.model_dump() if response.usage else None, 'raw': raw, 'finish_reason': response.choices[0].finish_reason})
                if response.choices[0].finish_reason == 'length':
                    raise ValueError('Truncated JSON output')
                raw = raw.strip()
                if raw.startswith('```'):
                    raw = raw.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
                output = json.loads(raw)
                validate(output)
                record.update({'validated': True, 'latency_seconds': time.monotonic() - start})
                records.append(record)
                return (output, records, None)
            except Exception as exc:
                error = redact(type(exc).__name__ + ': ' + str(exc))
                record.update({'error': error, 'latency_seconds': time.monotonic() - start})
                records.append(record)
                if getattr(exc, 'status_code', None) in [401, 402, 403] or 'model_not_found' in error.lower():
                    self.abort.set()
                    raise RuntimeError('API credential/quota failure: ' + error) from exc
        return (None, records, error)


# Time, relationships and state transitions
RELATIONS = {'novel', 'duplicate', 'compatible', 'supersedes', 'conflict', 'uncertain'}

def norm(x):
    return re.sub('[\\s\\W_]+', '', unicodedata.normalize('NFKC', str(x)).lower())

def date_ok(x):
    try:
        return isinstance(x, str) and datetime.date.fromisoformat(x).isoformat() == x
    except ValueError:
        return False

def dates_in(text):
    result = set()
    for y, m, d in re.findall('((?:19|20)\\d{2})\\s*[年\\-/]\\s*(\\d{1,2})\\s*[月\\-/]\\s*(\\d{1,2})', text):
        try:
            result.add(datetime.date(int(y), int(m), int(d)).isoformat())
        except ValueError:
            pass
    return result

def query_date(question, endpoint):
    dates = dates_in(question)
    return next(iter(dates)) if len(dates) == 1 else endpoint

def scope_compatible(a, b):
    for key in ['period', 'region', 'version', 'stage']:
        av = a.get('qualifiers', {}).get(key, '')
        bv = b.get('qualifiers', {}).get(key, '')
        if av and bv and (av != 'unknown') and (bv != 'unknown') and (norm(av) != norm(bv)):
            return False
    return True

def same_slot(a, b):
    return all((norm(a[k]) == norm(b[k]) for k in ['subject', 'predicate', 'slot'])) and scope_compatible(a, b)

def exact_scope(a, b):
    return all((norm(a.get('qualifiers', {}).get(k, '')) == norm(b.get('qualifiers', {}).get(k, '')) for k in ['period', 'region', 'version'])) and a.get('qualifiers', {}).get('stage') != 'planned' and (b.get('qualifiers', {}).get('stage') != 'planned')

def exact_fact(a, b):
    return same_slot(a, b) and norm(a['value']) == norm(b['value']) and (a.get('qualifiers', {}) == b.get('qualifiers', {})) and (a.get('effective_from') == b.get('effective_from'))

def exclusive(f):
    if f.get('cardinality') != 'single':
        return False
    if f.get('predicate') in ['executive', 'legal', 'capital', 'location', 'ownership']:
        return True
    if f.get('predicate') == 'financial':
        return bool(f.get('qualifiers', {}).get('period'))
    if f.get('predicate') == 'product_spec':
        return bool(f.get('qualifiers', {}).get('version'))
    return False

def requires_update(relation):
    return int(relation in ['novel', 'compatible', 'supersedes', 'conflict'])

class Ledger:

    def __init__(self, initial, cutoff, endpoint=None):
        if not date_ok(cutoff):
            raise ValueError('cutoff must be YYYY-MM-DD')
        endpoint = endpoint or datetime.date.today().isoformat()
        if not date_ok(endpoint):
            raise ValueError('endpoint must be YYYY-MM-DD')
        self.cutoff = cutoff
        self.endpoint = endpoint
        self.facts = {}
        self.states = {}
        self.events = []
        self.watermark = max([x.get('published_at', '') for x in initial if x.get('published_at')] + [''])
        self.processed = set()
        for f in initial:
            self._add(f, 'active')

    def _add(self, f, status, **kwargs):
        self.facts[f['fact_id']] = copy.deepcopy(f)
        self.states[f['fact_id']] = {'status': status, 'valid_from': f.get('effective_from'), 'valid_to': None, 'source_ids': [f['source_id']], 'conflict_group': '', **kwargs}

    def candidates(self, f, limit=12):
        candidates = [x for fid, x in self.facts.items() if self.states[fid]['status'] not in ['duplicate'] and x['predicate'] == f['predicate']]

        def rank(x):
            overlap = len(set(norm(f['statement'])) & set(norm(x['statement'])))
            return (not same_slot(f, x), norm(f['subject']) != norm(x['subject']), self.states[x['fact_id']]['status'] not in ['active', 'conflicted'], -overlap, -int((x.get('effective_from') or '0000-00-00').replace('-', '')), x['fact_id'])
        return sorted(candidates, key=rank)[:limit]

    def ingest(self, f, decision, source_watermark=None):
        fid = f['fact_id']
        relation = decision['relation']
        assert relation in RELATIONS
        if fid in self.processed:
            return {'action': 'repeated_input', 'fact_id': fid}
        self.processed.add(fid)
        matched = [self.facts[i] for i in decision.get('matched_ids', []) if i in self.facts]
        before = self.watermark if source_watermark is None else source_watermark
        branch = 'explicit_new' if f.get('explicit_update') and f.get('published_at', '') > before else 'ambiguous_or_late'
        self.watermark = max(self.watermark, f.get('published_at', ''))
        action = 'add'
        gated = False
        active_related = [x for x in self.facts.values() if same_slot(f, x) and self.states[x['fact_id']]['status'] in ['active', 'conflicted']]
        later = [x for x in active_related if exact_scope(f, x) and exclusive(f) and exclusive(x) and f.get('effective_from') and x.get('effective_from') and (f['effective_from'] < x['effective_from']) and (norm(f['value']) != norm(x['value']))]
        if later and relation != 'uncertain':
            end = min((x['effective_from'] for x in later))
            self._add(f, 'history', valid_to=end)
            action = 'history'
        elif relation == 'duplicate':
            exact = [x for x in matched if exact_fact(f, x)]
            if exact:
                target = exact[0]['fact_id']
                self._add(f, 'duplicate', duplicate_of=target)
                self.states[target]['source_ids'] = sorted(set(self.states[target]['source_ids'] + [f['source_id']]))
                action = 'merge_duplicate'
            else:
                self._add(f, 'pending_review')
                action = 'pending_review'
                gated = True
        elif relation == 'supersedes':
            targets = [x for x in matched if self.states[x['fact_id']]['status'] in ['active', 'conflicted'] and same_slot(f, x) and exact_scope(f, x) and exclusive(f) and exclusive(x) and f.get('effective_from') and f.get('explicit_update') and (f.get('qualifiers', {}).get('stage') == 'actual') and (x.get('effective_from') and f['effective_from'] > x['effective_from'] or (not x.get('effective_from') and x.get('partition') == 'k0' and (f['effective_from'] >= self.cutoff)))]
            import re
            replacement = bool(re.search('接任|继任|取代|变更为|调整为|更正|任命|聘任|改任|替代|增至|减至', f.get('evidence_text', '')))
            if targets and replacement:
                self._add(f, 'active')
                for old in targets:
                    st = self.states[old['fact_id']]
                    st.update({'status': 'superseded', 'valid_to': f['effective_from'], 'superseded_by': fid})
                action = 'supersede'
            else:
                self._conflict_or_review(f, matched)
                action = 'conflict' if self.states[fid]['status'] == 'conflicted' else 'pending_review'
                gated = True
        elif relation == 'conflict':
            self._conflict_or_review(f, matched)
            action = 'conflict' if self.states[fid]['status'] == 'conflicted' else 'pending_review'
        elif relation == 'uncertain':
            self._add(f, 'pending_review')
            action = 'pending_review'
        else:
            self._add(f, 'active')
            action = 'add'
        event = {'fact_id': fid, 'branch': branch, 'relation': relation, 'matched_ids': decision.get('matched_ids', []), 'action': action, 'safety_gate_changed_action': gated, 'update_needed': requires_update(relation), 'reason': decision.get('reason', ''), 'watermark_before': before, 'published_at': f.get('published_at', ''), 'effective_from': f.get('effective_from')}
        self.events.append(event)
        return event

    def _conflict_or_review(self, f, matched):
        targets = [x for x in matched if same_slot(f, x) and exact_scope(f, x) and exclusive(f) and exclusive(x) and (norm(f['value']) != norm(x['value']))]
        if not targets:
            self._add(f, 'pending_review')
            return
        group = hashlib.sha256(json.dumps(sorted([f['fact_id']] + [x['fact_id'] for x in targets])).encode()).hexdigest()[:16]
        self._add(f, 'conflicted', conflict_group=group)
        for old in targets:
            self.states[old['fact_id']]['conflict_group'] = group
            if self.states[old['fact_id']]['status'] == 'active':
                self.states[old['fact_id']]['status'] = 'conflicted'

    def visible_ids(self, target_date):
        result = []
        for fid, st in self.states.items():
            if st['status'] in ['duplicate', 'pending_review']:
                continue
            if st.get('valid_from') and st['valid_from'] > target_date:
                continue
            if st.get('valid_to') and st['valid_to'] <= target_date:
                continue
            result.append(fid)
        return result

    def export(self):
        return {'cutoff': self.cutoff, 'endpoint': self.endpoint, 'watermark': self.watermark, 'states': self.states, 'events': self.events, 'processed': sorted(self.processed)}


# Source-grounded atomic fact extraction
PREDICATES = {'executive', 'legal', 'capital', 'location', 'ownership', 'product_spec', 'product_release', 'financial', 'cooperation', 'patent', 'other'}

def payload(units):
    return {'units': [{k: v for k, v in u.items() if k not in ['source_metadata', 'partition', 'source_id']} for u in units]}

def validate(output, units):
    rows = output['units']
    mapping = {u['unit_id']: u for u in units}
    assert len(rows) == len(units) and {x['unit_id'] for x in rows} == set(mapping), 'unit ID coverage'
    for row in rows:
        unit = mapping[row['unit_id']]
        spans = {s['id']: s for s in unit['spans']}
        assert isinstance(row['facts'], list) and len(row['facts']) <= 8
        for fact in row['facts']:
            assert fact['subject_kind'] in ['company', 'product', 'person', 'project', 'patent', 'other']
            assert fact['predicate'] in PREDICATES
            for key in ['subject', 'slot', 'value', 'statement']:
                assert isinstance(fact[key], str) and 0 < len(fact[key]) <= 700, key
            q = fact['qualifiers']
            required = {'period', 'region', 'version', 'stage'}
            assert isinstance(q, dict) and set(q) <= required and all((isinstance(x, str) for x in q.values())), 'qualifiers keys/types'
            missing = sorted(required - set(q))
            fact['schema_defaults_applied'] = missing
            fact['qualifiers'] = {'period': '', 'region': '', 'version': '', 'stage': 'unknown', **q}
            q = fact['qualifiers']
            assert q['stage'] in ['actual', 'planned', 'unknown'], 'stage must be actual/planned/unknown'
            assert fact['cardinality'] in ['single', 'multi', 'unknown'] and isinstance(fact['explicit_update'], bool)
            assert isinstance(fact['span_ids'], list) and 0 < len(fact['span_ids']) <= 4 and all((sid in spans for sid in fact['span_ids'])), 'evidence span scope'
            date = fact['effective_from']
            assert date is None or date_ok(date), 'effective date format'
            assert isinstance(fact['time_span_ids'], list) and all((sid in spans for sid in fact['time_span_ids']))
            if date is not None:
                assert date in dates_in(''.join((spans[sid]['text'] for sid in fact['time_span_ids']))), 'effective date lacks exact source date'

def materialize(output, units):
    mapping = {u['unit_id']: u for u in units}
    facts = []
    for row in output['units']:
        unit = mapping[row['unit_id']]
        spans = {s['id']: s for s in unit['spans']}
        for item in row['facts']:
            item = dict(item)
            raw_subject = item['subject']
            item['subject'] = unit['company'] if norm(raw_subject) == norm(unit['company']) else raw_subject
            item['raw_subject'] = raw_subject
            item['subject_resolution'] = 'exact_owner_name' if item['subject'] == unit['company'] else 'preserved_named_entity_or_unresolved_alias'
            evidence = [spans[sid] for sid in dict.fromkeys(item['span_ids'])]
            text = '\n'.join((s['text'] for s in evidence))
            fid = sha([unit['source_id'], item['subject'], item['predicate'], item['slot'], item['value'], item['qualifiers'], item['effective_from'], item['span_ids']])[:32]
            facts.append({**item, 'fact_id': fid, 'company': unit['company'], 'source_id': unit['source_id'], 'partition': unit['partition'], 'published_at': unit['published_at'], 'source_metadata': unit['source_metadata'], 'unit_id': unit['unit_id'], 'evidence': evidence, 'evidence_text': text, 'extraction_fallback': False})
    return facts

def fallback(unit, reason):
    return [{'fact_id': sha([unit['source_id'], s['id'], 'unparsed'])[:32], 'company': unit['company'], 'source_id': unit['source_id'], 'partition': unit['partition'], 'published_at': unit['published_at'], 'source_metadata': unit['source_metadata'], 'unit_id': unit['unit_id'], 'subject_kind': 'company', 'subject': unit['company'], 'predicate': 'other', 'slot': '未解析来源片段', 'value': s['text'], 'statement': s['text'], 'qualifiers': {'period': '', 'region': '', 'version': '', 'stage': 'unknown'}, 'effective_from': None, 'time_span_ids': [], 'explicit_update': False, 'cardinality': 'unknown', 'span_ids': [s['id']], 'evidence': [s], 'evidence_text': s['text'], 'extraction_fallback': True, 'fallback_reason': reason} for s in unit['spans']]

class FactExtractor:

    def __init__(self, model_client):
        self.client = model_client

    def extract(self, sources):
        units = []
        source_map = {s['source_id']: s for s in sources}
        for doc in sources:
            spans = [{'id': f'S{i // 200:04d}', 'text': doc['text'][i:i + 200], 'start': i, 'end': min(i + 200, len(doc['text']))} for i in range(0, len(doc['text']), 200)]
            for start in range(0, len(spans), 7):
                chosen = spans[start:start + 8]
                if start and len(chosen) == 1:
                    continue
                units.append({'unit_id': sha([doc['source_id'], start])[:16], 'company': doc['company'], 'source_id': doc['source_id'], 'partition': doc['partition'], 'published_at': doc['published_at'], 'source_metadata': doc['metadata'], 'spans': chosen})
        facts = {}
        trace = []
        for offset in range(0, len(units), 3):
            batch = units[offset:offset + 3]
            output, calls, error = self.client.chat(EXTRACT, payload(batch), 8192, lambda x: validate(x, batch), attempts=2)
            built = []
            recoveries = []
            if error is None:
                built = materialize(output, batch)
            else:
                for unit in batch:
                    output, extra, err = self.client.chat(EXTRACT, payload([unit]), 8192, lambda x: validate(x, [unit]), attempts=1)
                    recoveries.append({'unit_id': unit['unit_id'], 'attempts': extra, 'error': err})
                    built.extend(materialize(output, [unit]) if err is None else fallback(unit, err))
            for unit in batch:
                if not any((f['unit_id'] == unit['unit_id'] for f in built)):
                    built.extend(fallback(unit, 'No atomic fact returned; raw source preserved'))
            for fact in built:
                fact['observed_at'] = source_map[fact['source_id']].get('observed_at', '')
                facts[fact['fact_id']] = fact
            trace.append({'unit_ids': [u['unit_id'] for u in batch], 'attempts': calls, 'recoveries': recoveries, 'error': error})
        return (list(facts.values()), trace)


# Consistency decisions
class RelationClassifier:

    def __init__(self, model_client):
        self.client = model_client

    def classify(self, incoming, candidates, states, cutoff):
        if incoming.get('extraction_fallback'):
            return ({'relation': 'uncertain', 'matched_ids': [], 'reason': 'Unparsed source fallback retained for review'}, [], 'deterministic_unparsed')
        exact = [f['fact_id'] for f in candidates if exact_fact(incoming, f)]
        if exact:
            return ({'relation': 'duplicate', 'matched_ids': exact[:1], 'reason': 'Exact canonical fact, scope and effective date match'}, [], 'deterministic_duplicate')
        if not candidates:
            return ({'relation': 'novel', 'matched_ids': [], 'reason': 'No same-predicate candidate in maintained state'}, [], 'deterministic_no_candidate')
        ids = {f['fact_id'] for f in candidates}

        def validate(output):
            if output.get('relation') not in RELATIONS or not isinstance(output.get('reason'), str):
                raise ValueError('Invalid relation or reason')
            if not isinstance(output.get('matched_ids'), list) or not set(output['matched_ids']) <= ids:
                raise ValueError('matched_ids must reference actual candidates')
            if output['relation'] in ['duplicate', 'supersedes', 'conflict'] and (not output['matched_ids']):
                raise ValueError('This relation requires matched candidate IDs')
        payload = {'cutoff': cutoff, 'incoming': incoming, 'candidates': candidates, 'candidate_states': states}
        output, records, error = self.client.chat(RELATE, payload, 1200, validate, attempts=2)
        if error:
            output = {'relation': 'uncertain', 'matched_ids': [], 'reason': 'Technical classifier failure; retained for review. ' + error}
        return (output, records, 'llm' if error is None else 'technical_failure_pending')


# Current and historical retrieval views
class SelectivePolicyView:

    def __init__(self, db, facts, ledger, as_of=None, top_k=4):
        self.db = db
        self.facts = facts
        self.ledger = ledger
        self.top_k = top_k
        self.fixed_as_of = as_of
        self.target_date = as_of or datetime.date.today().isoformat()
        if not date_ok(self.target_date):
            raise ValueError('as_of must be YYYY-MM-DD')

    def set_question(self, question):
        self.target_date = self.fixed_as_of or query_date(question, datetime.date.today().isoformat())

    @property
    def allowed_ids(self):
        return [fid for fid, state in self.ledger['states'].items() if state['status'] not in ['duplicate', 'pending_review'] and (not state.get('valid_from') or state['valid_from'] <= self.target_date) and (not state.get('valid_to') or self.target_date < state['valid_to'])]

    def similarity_search(self, query, k=4):
        from langchain_core.documents import Document
        if k != self.top_k:
            raise ValueError('Retrieval k must match the configured policy')
        allowed = self.allowed_ids
        if not allowed:
            return []
        docs = self.db.similarity_search(query, k=k, filter={'fact_id': {'$in': allowed}})
        result = []
        for doc in docs:
            fid = doc.metadata['fact_id']
            if fid not in allowed:
                raise ValueError('Vector database returned a fact outside the visible state')
            state = self.ledger['states'][fid]
            metadata = dict(doc.metadata)
            metadata.update({'knowledge_state': state['status'], 'valid_from': state.get('valid_from') or 'unknown', 'valid_to': state.get('valid_to') or '', 'conflict_group': state.get('conflict_group', ''), 'supporting_source_ids': state['source_ids']})
            result.append(Document(page_content=doc.page_content, metadata=metadata))
        return result


# Knowledge maintenance interface
class SelectiveKnowledgeBase:
    """One writer per company. Runtime state and audit traces stay outside source datasets."""

    def __init__(self, settings=None, model_client=None, vector_manager=None):
        self.settings = settings or Settings.from_env()
        self.client = model_client or JSONModelClient(self.settings)
        self.extractor = FactExtractor(self.client)
        self.classifier = RelationClassifier(self.client)
        self.vectors = vector_manager or VectorDBManager(settings=self.settings)

    def state_path(self, company):
        return self.settings.runtime_dir / 'companies' / stable_company_id(company) / 'state.json'

    def load(self, company):
        path = self.state_path(company)
        if not path.exists():
            raise FileNotFoundError('Initialize this company from source documents first: ' + company)
        state = read_json(path)
        if state['company'] != company or set(state['facts']) != set(state['ledger']['states']):
            raise ValueError('Inconsistent company knowledge state')
        return state

    def _sources(self, company, documents, partition):
        result, seen = ([], {})
        for number, doc in enumerate(documents):
            if doc.get('company', company) != company:
                raise ValueError('Source collection owner does not match company')
            text = doc.get('text', doc.get('content'))
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Each source needs nonempty raw text; QA records are not source documents')
            metadata = dict(doc.get('metadata') or {})
            for key in ['title', 'media', 'link', 'refer']:
                if key in doc and key not in metadata:
                    metadata[key] = doc[key]
            published = doc.get('published_at', doc.get('publish_date', metadata.get('publish_date', ''))) or ''
            observed = doc.get('observed_at') or ''
            if published and (not date_ok(published)):
                raise ValueError('published_at must be YYYY-MM-DD or empty')
            if observed and (not date_ok(observed)):
                raise ValueError('observed_at must be YYYY-MM-DD or empty')
            sid = doc.get('source_id') or sha([company, published, text])[:32]
            if not isinstance(sid, str) or not sid:
                raise ValueError('source_id must be a nonempty string')
            metadata.update({'source': metadata.get('source') or doc.get('source') or sid, 'publish_date': published})
            row = {'source_id': sid, 'company': company, 'partition': partition, 'text': text, 'published_at': published, 'observed_at': observed, 'metadata': metadata}
            if sid in seen:
                if seen[sid]['text'] != text or seen[sid]['published_at'] != published:
                    raise ValueError('Different source contents share the same source_id')
                continue
            seen[sid] = row
            result.append(row)
        if not result:
            raise ValueError('At least one source document is required')
        return result

    def _audit(self, company, operation, payload):
        directory = self.state_path(company).parent / 'audit'
        identifier = utc().replace(':', '-') + '_' + sha(payload)[:10]
        write_json(directory / (identifier + '.json'), {'operation': operation, **payload})

    def initialize(self, company, documents, cutoff):
        if self.state_path(company).exists():
            raise FileExistsError('Company already initialized; use update()')
        if not date_ok(cutoff):
            raise ValueError('cutoff must be the initial knowledge boundary in YYYY-MM-DD')
        sources = self._sources(company, documents, 'k0')
        facts, trace = self.extractor.extract(sources)
        ledger = Ledger(facts, cutoff)
        self.vectors.index_facts(company, facts)
        state = {'schema_version': 1, 'company': company, 'created_utc': utc(), 'sources': {s['source_id']: s for s in sources}, 'facts': {f['fact_id']: f for f in facts}, 'ledger': ledger.export()}
        write_json(self.state_path(company), state)
        self._audit(company, 'initialize', {'extraction': trace, 'facts': len(facts)})
        return {'company': company, 'sources': len(sources), 'facts': len(facts)}

    def update(self, company, documents):
        state = self.load(company)
        incoming = self._sources(company, documents, 'delta')
        fresh = []
        for source in incoming:
            old = state['sources'].get(source['source_id'])
            if old is not None:
                if old['text'] != source['text'] or old['published_at'] != source['published_at']:
                    raise ValueError('Existing source ID cannot be reused for changed contents')
            else:
                fresh.append(source)
        if not fresh:
            return {'company': company, 'sources': 0, 'facts': 0, 'actions': {}, 'already_seen': True}
        if all((s['observed_at'] for s in fresh)):
            fresh = sorted(fresh, key=lambda s: s['observed_at'])
        facts, extraction_trace = self.extractor.extract(fresh)
        previous = state['ledger']
        ledger = Ledger([], previous['cutoff'], previous['endpoint'])
        ledger.facts = copy.deepcopy(state['facts'])
        ledger.states = copy.deepcopy(previous['states'])
        ledger.events = copy.deepcopy(previous['events'])
        ledger.watermark = previous['watermark']
        ledger.processed = set(previous['processed'])
        relation_trace, events = ([], [])
        for arrival, source in enumerate(fresh):
            watermark = ledger.watermark
            for fact in sorted([f for f in facts if f['source_id'] == source['source_id']], key=lambda f: f['fact_id']):
                candidates = ledger.candidates(fact, self.settings.relation_candidates)
                decision, calls, mode = self.classifier.classify(fact, candidates, {f['fact_id']: ledger.states[f['fact_id']] for f in candidates}, ledger.cutoff)
                event = ledger.ingest(fact, decision, source_watermark=watermark)
                event.update({'source_id': source['source_id'], 'observed_at': source['observed_at'], 'arrival_index': arrival, 'decision_source': mode, 'candidate_ids': [f['fact_id'] for f in candidates]})
                events.append(event)
                relation_trace.append({'fact_id': fact['fact_id'], 'decision': decision, 'attempts': calls})
        self.vectors.index_facts(company, facts)
        state['facts'] = ledger.facts
        state['ledger'] = ledger.export()
        state['sources'].update({s['source_id']: s for s in fresh})
        state['updated_utc'] = utc()
        write_json(self.state_path(company), state)
        self._audit(company, 'update', {'extraction': extraction_trace, 'relations': relation_trace, 'events': events})
        from collections import Counter
        return {'company': company, 'sources': len(fresh), 'facts': len(facts), 'actions': dict(Counter((e['action'] for e in events)))}

    def view(self, company, question='', as_of=None):
        state = self.load(company)
        view = SelectivePolicyView(self.vectors.collection(company), state['facts'], state['ledger'], as_of=as_of, top_k=self.settings.top_k)
        view.set_question(question)
        return view

    def inspect(self, company):
        from collections import Counter
        state = self.load(company)
        return {'company': company, 'sources': len(state['sources']), 'facts': len(state['facts']), 'states': dict(Counter((s['status'] for s in state['ledger']['states'].values()))), 'cutoff': state['ledger']['cutoff'], 'watermark': state['ledger']['watermark']}
