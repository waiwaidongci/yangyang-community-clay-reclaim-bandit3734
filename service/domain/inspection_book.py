"""抽检簿：把十二签公平地分配给各查法，并跟踪领签、回单与停桶。

业务规则（与 docs/INSPECTION_BOOK.md 对应）：

- 一本簿固定 ``SLIP_COUNT``（12）签，最多 8 只桶、8 种污染情形、6 种查法。
- 每签填一种查法，查法可重用；任一签号被摸到的机会相同。
- 查法列出若干桶并按整克计损；污染情形列出会脏的桶。只要签上查法的桶
  集合与污染情形的脏桶集合有交集，该签就能检出这种污染。
- 站长给每个整克损耗上限，本模块给出该上限下最均衡（最易漏的情形也尽量
  多签覆盖）且最省泥的填法；填不满十二签的上限明确标出。
- 窑工给出“保几签、损几克”的实办目标；达不到时按“先少缺几签、再少超
  几克”的确定性次序给折中簿，并附完整帕累托前沿。
- 领走的签保留当时桶号与实耗；停桶只停用尚余签上的查法，已领签仍可回单。
"""
from __future__ import annotations

from itertools import combinations_with_replacement

from ..codec import encode, payload_hash
from ..errors import ServiceError
from .editions import identifier, integer

SLIP_COUNT = 12
MAX_BINS = 8
MAX_SCENARIOS = 8
MAX_METHODS = 6
MAX_COST = 100


# --------------------------------------------------------------------------- #
# 纯函数：校验、掩码与组合枚举
# --------------------------------------------------------------------------- #
def _name_list(values, label, minimum, maximum):
    if not isinstance(values, list) or not minimum <= len(values) <= maximum:
        raise ValueError(f'{label} 必须是 {minimum}–{maximum} 个标识符的数组')
    cleaned = [identifier(value, label) for value in values]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f'{label} 内的标识符不得重复')
    return cleaned


def _member_list(values, label, known):
    if not isinstance(values, list) or not values:
        raise ValueError(f'{label} 必须是非空数组')
    cleaned = []
    for value in values:
        name = identifier(value, label)
        if name not in known:
            raise ValueError(f'{label} 引用了未登记的桶 {name}')
        cleaned.append(name)
    return cleaned


def validate_spec(spec):
    """校验并归一化开簿规格，返回 (桶, 情形, 查法, 情形掩码, 查法掩码/成本)。"""
    bins = _name_list(spec['bins'], 'bins', 2, MAX_BINS)
    bin_index = {name: offset for offset, name in enumerate(bins)}

    raw_scenarios = spec.get('scenarios', [])
    if not isinstance(raw_scenarios, list) or not 1 <= len(raw_scenarios) <= MAX_SCENARIOS:
        raise ValueError(f'scenarios 必须是 1–{MAX_SCENARIOS} 个对象的数组')
    scenario_masks = []
    for entry in raw_scenarios:
        if not isinstance(entry, dict):
            raise ValueError('每个污染情形必须是对象')
        name = identifier(entry['name'], 'scenario.name')
        if any(row['name'] == name for row in scenario_masks):
            raise ValueError(f'污染情形名称重复：{name}')
        dirty = _member_list(entry.get('dirty_bins', []), 'scenario.dirty_bins', bin_index)
        scenario_masks.append({'name': name,
                               'mask': sum(1 << bin_index[item] for item in dict.fromkeys(dirty))})

    raw_methods = spec.get('methods', [])
    if not isinstance(raw_methods, list) or not 1 <= len(raw_methods) <= MAX_METHODS:
        raise ValueError(f'methods 必须是 1–{MAX_METHODS} 个对象的数组')
    methods, method_masks = [], []
    for entry in raw_methods:
        if not isinstance(entry, dict):
            raise ValueError('每种查法必须是对象')
        name = identifier(entry['name'], 'method.name')
        if any(row['name'] == name for row in methods):
            raise ValueError(f'查法名称重复：{name}')
        covered = _member_list(entry.get('bins', []), 'method.bins', bin_index)
        cost = integer(entry['cost_g'], 'method.cost_g', 1, MAX_COST)
        method = {'name': name, 'bins': list(dict.fromkeys(covered)), 'cost_g': cost}
        methods.append(method)
        method_masks.append({'name': name, 'cost_g': cost,
                             'mask': sum(1 << bin_index[item] for item in method['bins'])})

    covered_bins = 0
    for row in method_masks:
        covered_bins |= row['mask']
    missing = [name for name, offset in bin_index.items() if not covered_bins & (1 << offset)]
    if missing:
        raise ValueError(f'没有任何查法能检查桶：{", ".join(missing)}')
    return bins, scenario_masks, methods, method_masks


def compositions(parts, total):
    """枚举把 ``total`` 个相同签位分给 ``parts`` 种查法的全部非负整数方案。

    方案数为 C(total+parts-1, parts-1)；在 12 签、6 查法上限下仅 6188 个。
    """
    if parts == 1:
        yield (total,)
        return
    for cuts in combinations_with_replacement(range(total + 1), parts - 1):
        previous = 0
        allocation = []
        for cut in cuts:
            allocation.append(cut - previous)
            previous = cut
        allocation.append(total - previous)
        yield tuple(allocation)


def evaluate(allocation, method_masks, scenario_masks):
    """计算某个分配方案的成本、各情形覆盖签数和最易漏情形的保底签数。"""
    cost = sum(count * row['cost_g'] for count, row in zip(allocation, method_masks))
    coverage = []
    for scenario in scenario_masks:
        hits = sum(count for count, method in zip(allocation, method_masks)
                   if method['mask'] & scenario['mask'])
        coverage.append(hits)
    guarantee = min(coverage) if coverage else 0
    return {'cost_g': cost, 'coverage': coverage, 'guarantee': guarantee, 'allocation': allocation}


def enumerate_plans(remaining, method_masks, scenario_masks):
    """枚举全部恰好填满 ``remaining`` 签的方案，按确定性次序排序。"""
    plans = [evaluate(allocation, method_masks, scenario_masks)
             for allocation in compositions(len(method_masks), remaining)]
    # 保底签数越多越好；同样保底时越省泥越好；再用分配向量与覆盖向量破平。
    plans.sort(key=lambda row: (-row['guarantee'], row['cost_g'],
                                row['allocation'], tuple(-value for value in row['coverage'])))
    return plans


def describe_plan(plan, methods, scenarios):
    """把内部方案转成对外 JSON 结构。"""
    return {
        'fill': [{'method': method['name'], 'slips': count, 'cost_g': method['cost_g']}
                 for count, method in zip(plan['allocation'], methods) if count],
        'allocation': list(plan['allocation']),
        'cost_g': plan['cost_g'],
        'coverage': [{'scenario': scenario['name'], 'detectable_slips': hits}
                     for scenario, hits in zip(scenarios, plan['coverage'])],
        'guarantee': plan['guarantee'],
        'weakest': [scenario['name'] for scenario, hits in zip(scenarios, plan['coverage'])
                    if hits == plan['guarantee']],
    }


def best_for_cap(plans, budget):
    """在不超过 ``budget`` 的方案里取最优；没有可填满方案时返回 None。"""
    affordable = [plan for plan in plans if plan['cost_g'] <= budget]
    return affordable[0] if affordable else None


def resolve_target(plans, target_guarantee):
    """目标为 0 表示“不指定”，归一化为当前可填方案的理论最大保底。"""
    if target_guarantee:
        return target_guarantee
    return plans[0]['guarantee']


def compromise_plans(plans, target_guarantee, total_budget, sunk_g):
    """围绕窑工目标生成折中方案与帕累托前沿。

    ``total_budget`` 是整本簿（含已取走泥）的克数上限；方案成本只算尚余签，
    因此整本预计克数为 ``sunk_g + 方案成本``，超额按此口径计算。保底签数只
    统计尚可摸的签，缺签 = 目标保底 - 方案保底（不为负）。
    """
    candidates = []
    for plan in plans:
        total = sunk_g + plan['cost_g']
        deficit = max(0, target_guarantee - plan['guarantee'])
        excess = max(0, total - total_budget)
        candidates.append({**plan, 'total_g': total, 'deficit': deficit, 'excess': excess})
    frontier = []
    for candidate in candidates:
        dominated = any(
            other is not candidate
            and other['deficit'] <= candidate['deficit']
            and other['excess'] <= candidate['excess']
            and (other['deficit'], other['excess']) != (candidate['deficit'], candidate['excess'])
            for other in candidates
        )
        if not dominated:
            frontier.append(candidate)
    # 先少缺几签，再少超几克；同序时省泥优先，保证选择完全确定。
    frontier.sort(key=lambda row: (row['deficit'], row['excess'], row['total_g'],
                                   row['allocation']))
    feasible = [row for row in frontier if row['deficit'] == 0 and row['excess'] == 0]
    chosen = feasible[0] if feasible else frontier[0]
    return chosen, frontier


# --------------------------------------------------------------------------- #
# SQLite 表结构
# --------------------------------------------------------------------------- #
def configure(db):
    db.execute('''CREATE TABLE IF NOT EXISTS inspection_ledger(
        ledger_id TEXT PRIMARY KEY,
        fingerprint TEXT NOT NULL,
        spec_json TEXT NOT NULL,
        target_guarantee INTEGER NOT NULL,
        total_budget_g INTEGER NOT NULL,
        opened_at INTEGER NOT NULL,
        generation INTEGER NOT NULL
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS inspection_slip(
        ledger_id TEXT NOT NULL REFERENCES inspection_ledger(ledger_id),
        slip_no INTEGER NOT NULL,
        method TEXT,
        bins_json TEXT NOT NULL DEFAULT '[]',
        cost_g INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        drawn_at INTEGER,
        PRIMARY KEY(ledger_id, slip_no)
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS inspection_receipt(
        ledger_id TEXT NOT NULL,
        slip_no INTEGER NOT NULL,
        receipt_id TEXT NOT NULL,
        bins_json TEXT NOT NULL,
        cost_g INTEGER NOT NULL,
        submitted_at INTEGER NOT NULL,
        PRIMARY KEY(ledger_id, slip_no),
        UNIQUE(ledger_id, receipt_id)
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS inspection_suspension(
        ledger_id TEXT NOT NULL,
        bin TEXT NOT NULL,
        suspended_at INTEGER NOT NULL,
        reason TEXT NOT NULL,
        PRIMARY KEY(ledger_id, bin)
    )''')


# --------------------------------------------------------------------------- #
# 状态读取
# --------------------------------------------------------------------------- #
def _ledger_row(db, ledger_id, required=True):
    row = db.execute('SELECT * FROM inspection_ledger WHERE ledger_id=?', (ledger_id,)).fetchone()
    if row is None and required:
        raise ServiceError(404, 'unknown_inspection_ledger', '该批次尚未在选桶处开抽检簿')
    return row


def _load_spec(row):
    import json
    spec = json.loads(row['spec_json'])
    bins, scenario_masks, methods, method_masks = validate_spec(spec)
    return spec, bins, scenario_masks, methods, method_masks


def _slips(db, ledger_id):
    return [dict(row) for row in db.execute(
        'SELECT * FROM inspection_slip WHERE ledger_id=? ORDER BY slip_no', (ledger_id,))]


def _suspended(db, ledger_id):
    return {row['bin']: dict(row) for row in db.execute(
        'SELECT * FROM inspection_suspension WHERE ledger_id=? ORDER BY bin', (ledger_id,))}


def active_method_masks(method_masks, bins, suspended_bins):
    """停桶后剔除任何含暂停桶的查法；顺序保持开簿声明顺序。"""
    index = {name: offset for offset, name in enumerate(bins)}
    paused_mask = sum(1 << index[name] for name in suspended_bins)
    return [row for row in method_masks if not row['mask'] & paused_mask]


def active_full_methods(methods, suspended_bins):
    """与 :func:`active_method_masks` 同序，但保留 bins/cost_g 等完整字段。"""
    paused = set(suspended_bins)
    return [method for method in methods if not paused.intersection(method['bins'])]


def _snapshot_state(db, row):
    import json
    _, bins, scenario_masks, methods, method_masks = _load_spec(row)
    suspended = _suspended(db, row['ledger_id'])
    slips = _slips(db, row['ledger_id'])
    available = [slip for slip in slips if slip['status'] == 'available']
    used = [slip for slip in slips if slip['status'] in ('drawn', 'submitted')]
    sunk_g = sum(slip['cost_g'] for slip in used)
    remaining = len(available)
    enabled = active_method_masks(method_masks, bins, suspended)
    # 尚余签按“仍可用查法”计算各情形覆盖；已领签不再计入新一轮保底。
    coverage = [0] * len(scenario_masks)
    for slip in available:
        if slip['method'] is None:
            continue
        method = next((item for item in enabled if item['name'] == slip['method']), None)
        if method is None:
            continue
        for offset, scenario in enumerate(scenario_masks):
            if method['mask'] & scenario['mask']:
                coverage[offset] += 1
    guarantee = min(coverage) if coverage else 0
    planned_g = sum(slip['cost_g'] for slip in available if slip['method'] is not None)
    return {
        'ledger_id': row['ledger_id'],
        'generation': row['generation'],
        'bins': bins,
        'scenarios': [item['name'] for item in scenario_masks],
        'methods': methods,
        'suspended_bins': sorted(suspended),
        'target_guarantee': row['target_guarantee'],
        'total_budget_g': row['total_budget_g'],
        'slip_count': SLIP_COUNT,
        'remaining_slips': remaining,
        'used_slips': len(used),
        'sunk_g': sunk_g,
        'planned_remaining_g': planned_g,
        'total_planned_g': sunk_g + planned_g,
        'guarantee': guarantee,
        'coverage': [{'scenario': scenario['name'], 'detectable_remaining_slips': hits}
                     for scenario, hits in zip(scenario_masks, coverage)],
        'slips': [_slip_view(slip) for slip in slips],
        '_enabled': enabled,
        '_enabled_full': active_full_methods(methods, sorted(suspended)),
        '_scenario_masks': scenario_masks,
        '_methods': methods,
        '_method_masks': method_masks,
        '_bins': bins,
    }


def _slip_view(slip):
    import json
    return {
        'slip_no': slip['slip_no'],
        'status': slip['status'],
        'method': slip['method'],
        'bins': json.loads(slip['bins_json']),
        'cost_g': slip['cost_g'],
        'drawn_at': slip['drawn_at'],
    }


def public_snapshot(state):
    """对外快照：剥离内部缓存，且不修改任何已发签状态。"""
    return {key: value for key, value in state.items() if not key.startswith('_')}


# --------------------------------------------------------------------------- #
# 开簿、目标与重排
# --------------------------------------------------------------------------- #
def _write_slips(db, ledger_id, plan, methods, start_status='available', at=None, start_slip_no=1):
    """按连续签号展开分配向量，保证签号与查法次序稳定对应。

    调用方传入的 ``methods`` 必须是含 bins/cost_g 的完整查法对象。
    """
    slip_no = start_slip_no
    for count, method in zip(plan['allocation'], methods):
        for _ in range(count):
            db.execute(
                'INSERT INTO inspection_slip(ledger_id,slip_no,method,bins_json,cost_g,status,drawn_at)'
                ' VALUES(?,?,?,?,?,?,?)',
                (ledger_id, slip_no, method['name'], encode(method['bins']),
                 method['cost_g'], start_status, at))
            slip_no += 1
    return slip_no


def _rewrite_available(db, ledger_id, plan, methods, available_numbers):
    """按余签原签号集合回填，避免和已领签号冲突；签号升序、查法按声明序展开。"""
    cursor = iter(sorted(available_numbers))
    for count, method in zip(plan['allocation'], methods):
        for _ in range(count):
            slip_no = next(cursor)
            db.execute(
                'INSERT INTO inspection_slip(ledger_id,slip_no,method,bins_json,cost_g,status,drawn_at)'
                ' VALUES(?,?,?,?,?,\'available\',NULL)',
                (ledger_id, slip_no, method['name'], encode(method['bins']), method['cost_g']))


def _rewrite_unassigned(db, ledger_id, available_numbers):
    for slip_no in sorted(available_numbers):
        db.execute(
            'INSERT INTO inspection_slip(ledger_id,slip_no,method,bins_json,cost_g,status,drawn_at)'
            " VALUES(?,?,NULL,'[]',0,'available',NULL)",
            (ledger_id, slip_no))


def _replace_remaining(db, ledger_id, plan, methods):
    db.execute("DELETE FROM inspection_slip WHERE ledger_id=? AND status='available'", (ledger_id,))
    _write_slips(db, ledger_id, plan, methods)


def open_ledger(db, data):
    ledger_id = identifier(data['ledger_id'], 'ledger_id')
    at = integer(data['at'], 'at')
    spec = {key: data[key] for key in ('bins', 'scenarios', 'methods')}
    bins, scenario_masks, methods, method_masks = validate_spec(spec)
    fingerprint = payload_hash(spec)
    previous = db.execute('SELECT * FROM inspection_ledger WHERE ledger_id=?', (ledger_id,)).fetchone()
    if previous is not None:
        if previous['fingerprint'] != fingerprint:
            raise ServiceError(409, 'inspection_ledger_changed', '同一批次的抽检簿规格与已开簿不一致')
        return {'opened': False, 'ledger': ledger_id, 'fingerprint': fingerprint,
                'generation': previous['generation']}
    target_guarantee = integer(data.get('target_guarantee', 0), 'target_guarantee', 0, SLIP_COUNT)
    total_budget = integer(data.get('total_budget_g', 0), 'total_budget_g', 0, SLIP_COUNT * MAX_COST)
    plans = enumerate_plans(SLIP_COUNT, method_masks, scenario_masks)
    # 未给保签目标时，默认追求最均衡的簿（理论最大保底），两桶等权即各占六签。
    target_guarantee = resolve_target(plans, target_guarantee)
    # 未给预算时按最贵方案设上限，等价于“只受保签目标约束、自动选最省泥簿”。
    effective_budget = total_budget or max(plan['cost_g'] for plan in plans)
    chosen, frontier = compromise_plans(plans, target_guarantee, effective_budget, 0)
    db.execute('INSERT INTO inspection_ledger VALUES(?,?,?,?,?,?,?)',
               (ledger_id, fingerprint, encode(spec), target_guarantee, total_budget, at, 1))
    _write_slips(db, ledger_id, chosen, methods)
    return {'opened': True, 'ledger': ledger_id, 'fingerprint': fingerprint, 'generation': 1,
            'target_guarantee': target_guarantee,
            'plan': describe_plan(chosen, methods, scenario_masks),
            'feasible': chosen['deficit'] == 0 and (total_budget == 0 or chosen['excess'] == 0),
            'deficit': chosen['deficit'],
            'excess_g': chosen['excess'] if total_budget else 0}


def plan_ledger(db, data):
    row = _ledger_row(db, identifier(data['ledger_id'], 'ledger_id'))
    state = _snapshot_state(db, row)
    enabled = state['_enabled']
    scenario_masks = state['_scenario_masks']
    remaining = state['remaining_slips']
    if not enabled:
        return {'ledger': row['ledger_id'], 'remaining_slips': remaining,
                'feasible': False, 'reason': 'no_enabled_method',
                'plan': None, 'frontier': [], 'sunk_g': state['sunk_g']}
    target = integer(data.get('target_guarantee', state['target_guarantee']),
                     'target_guarantee', 0, SLIP_COUNT)
    if 'total_budget_g' in data:
        budget = integer(data['total_budget_g'], 'total_budget_g', 0, SLIP_COUNT * MAX_COST)
    elif state['total_budget_g']:
        budget = state['total_budget_g']
    else:
        # 未给预算时按当前可用查法的最贵方案设上限。
        budget = max(method['cost_g'] for method in enabled) * remaining
    plans = enumerate_plans(remaining, enabled, scenario_masks)
    target = resolve_target(plans, target)
    chosen, frontier = compromise_plans(plans, target, budget, state['sunk_g'])
    return {
        'ledger': row['ledger_id'],
        'generation': row['generation'],
        'remaining_slips': remaining,
        'sunk_g': state['sunk_g'],
        'remaining_budget_g': budget - state['sunk_g'],
        'target_guarantee': target,
        'total_budget_g': budget,
        'feasible': chosen['deficit'] == 0 and chosen['excess'] == 0,
        'deficit': chosen['deficit'],
        'excess_g': chosen['excess'],
        'plan': describe_plan(chosen, enabled, scenario_masks),
        'frontier': [{'deficit': item['deficit'], 'excess_g': item['excess'],
                      'total_g': item['total_g'],
                      'plan': describe_plan(item, enabled, scenario_masks)} for item in frontier],
    }


def apply_plan(db, data):
    """窑工定下实办目标并重填尚余签；只允许在尚未领签时整本重排。"""
    row = _ledger_row(db, identifier(data['ledger_id'], 'ledger_id'))
    state = _snapshot_state(db, row)
    if state['used_slips']:
        raise ServiceError(409, 'inspection_slips_already_drawn', '已有签被领走，只能停桶后重排余签，不能整本改簿')
    target = integer(data['target_guarantee'], 'target_guarantee', 0, SLIP_COUNT)
    budget = integer(data['total_budget_g'], 'total_budget_g', 0, SLIP_COUNT * MAX_COST)
    enabled = state['_enabled']
    enabled_full = state['_enabled_full']
    scenario_masks = state['_scenario_masks']
    plans = enumerate_plans(SLIP_COUNT, enabled, scenario_masks)
    target = resolve_target(plans, target)
    chosen, frontier = compromise_plans(plans, target, budget, 0)
    db.execute('UPDATE inspection_ledger SET target_guarantee=?, total_budget_g=?, generation=generation+1 '
               'WHERE ledger_id=?', (target, budget, row['ledger_id']))
    _replace_remaining(db, row['ledger_id'], chosen, enabled_full)
    return {'ledger': row['ledger_id'], 'generation': row['generation'] + 1,
            'feasible': chosen['deficit'] == 0 and chosen['excess'] == 0,
            'deficit': chosen['deficit'], 'excess_g': chosen['excess'],
            'plan': describe_plan(chosen, enabled, scenario_masks),
            'frontier': [{'deficit': item['deficit'], 'excess_g': item['excess'],
                          'total_g': item['total_g'],
                          'plan': describe_plan(item, enabled, scenario_masks)} for item in frontier]}


def budget_table(db, data):
    """逐档整克上限给出最难查情形的保底签数与填法，并标出填不满的档。"""
    row = _ledger_row(db, identifier(data['ledger_id'], 'ledger_id'))
    state = _snapshot_state(db, row)
    enabled = state['_enabled']
    scenario_masks = state['_scenario_masks']
    remaining = state['remaining_slips']
    sunk_g = state['sunk_g']
    if not enabled or remaining == 0:
        return {'ledger': row['ledger_id'], 'generation': row['generation'],
                'remaining_slips': remaining, 'sunk_g': sunk_g, 'levels': [],
                'note': 'no_enabled_method' if not enabled else 'no_remaining_slips'}
    plans = enumerate_plans(remaining, enabled, scenario_masks)
    cheapest = min(plan['cost_g'] for plan in plans)
    priciest = max(plan['cost_g'] for plan in plans)
    levels = []
    for cap in range(0, priciest + 1):
        plan = best_for_cap(plans, cap)
        if plan is None:
            # 连最便宜的整本填法都超档：该档填不满，明确标出来。
            levels.append({'cap_g': cap, 'total_g': sunk_g, 'fillable': False,
                           'guarantee': None, 'weakest': None, 'plan': None})
            continue
        described = describe_plan(plan, enabled, scenario_masks)
        levels.append({'cap_g': cap, 'total_g': sunk_g + plan['cost_g'], 'fillable': True,
                       'guarantee': plan['guarantee'], 'weakest': described['weakest'],
                       'plan': described})
    return {'ledger': row['ledger_id'], 'generation': row['generation'],
            'remaining_slips': remaining, 'sunk_g': sunk_g,
            'minimum_full_cap_g': cheapest, 'levels': levels}


# --------------------------------------------------------------------------- #
# 领签、回单、停桶
# --------------------------------------------------------------------------- #
def draw_slip(db, data, rng):
    row = _ledger_row(db, identifier(data['ledger_id'], 'ledger_id'))
    at = integer(data['at'], 'at')
    slips = _slips(db, row['ledger_id'])
    available = [slip for slip in slips if slip['status'] == 'available' and slip['method'] is not None]
    if not available:
        if any(slip['status'] == 'available' for slip in slips):
            raise ServiceError(409, 'no_enabled_method', '可用查法已全部停用，停止领签')
        raise ServiceError(409, 'no_slip_available', '十二签已全部领走')
    slip = available[rng.range(len(available))]
    db.execute("UPDATE inspection_slip SET status='drawn', drawn_at=? WHERE ledger_id=? AND slip_no=?",
               (at, row['ledger_id'], slip['slip_no']))
    view = _slip_view({**slip, 'status': 'drawn', 'drawn_at': at})
    return {'ledger': row['ledger_id'], **view}


def submit_receipt(db, data):
    import json
    row = _ledger_row(db, identifier(data['ledger_id'], 'ledger_id'))
    slip_no = integer(data['slip_no'], 'slip_no', 1, SLIP_COUNT)
    receipt_id = identifier(data['receipt_id'], 'receipt_id')
    at = integer(data['at'], 'at')
    slip = db.execute('SELECT * FROM inspection_slip WHERE ledger_id=? AND slip_no=?',
                      (row['ledger_id'], slip_no)).fetchone()
    if slip is None:
        raise ServiceError(404, 'unknown_slip', '签号不存在')
    if slip['status'] not in ('drawn', 'submitted'):
        raise ServiceError(409, 'slip_not_drawn', '该签尚未被领走，不能交检验回单')
    previous = db.execute('SELECT * FROM inspection_receipt WHERE ledger_id=? AND slip_no=?',
                          (row['ledger_id'], slip_no)).fetchone()
    if previous is not None:
        if previous['receipt_id'] != receipt_id:
            raise ServiceError(409, 'receipt_clash', '该签已有检验回单')
        return {'recorded': False, 'ledger': row['ledger_id'], 'slip_no': slip_no,
                'receipt_id': receipt_id, 'bins': json.loads(previous['bins_json']),
                'cost_g': previous['cost_g']}
    db.execute("UPDATE inspection_slip SET status='submitted' WHERE ledger_id=? AND slip_no=?",
               (row['ledger_id'], slip_no))
    db.execute('INSERT INTO inspection_receipt VALUES(?,?,?,?,?,?)',
               (row['ledger_id'], slip_no, receipt_id, slip['bins_json'], slip['cost_g'], at))
    return {'recorded': True, 'ledger': row['ledger_id'], 'slip_no': slip_no,
            'receipt_id': receipt_id, 'bins': json.loads(slip['bins_json']),
            'cost_g': slip['cost_g']}


def suspend_bin(db, data):
    row = _ledger_row(db, identifier(data['ledger_id'], 'ledger_id'))
    bin_name = identifier(data['bin'], 'bin')
    at = integer(data['at'], 'at')
    reason = identifier(data.get('reason', 'late_contamination'), 'reason')
    before = _snapshot_state(db, row)
    if bin_name not in before['_bins']:
        raise ServiceError(404, 'unknown_bin', '该桶不在本抽检簿内')
    already = db.execute('SELECT 1 FROM inspection_suspension WHERE ledger_id=? AND bin=?',
                         (row['ledger_id'], bin_name)).fetchone()
    if already:
        return {'suspended': False, 'ledger': row['ledger_id'], 'bin': bin_name,
                'generation': row['generation']}
    remaining = before['remaining_slips']
    available_numbers = [slip['slip_no'] for slip in before['slips'] if slip['status'] == 'available']
    db.execute('INSERT INTO inspection_suspension VALUES(?,?,?,?)',
               (row['ledger_id'], bin_name, at, reason))
    db.execute("DELETE FROM inspection_slip WHERE ledger_id=? AND status='available'", (row['ledger_id'],))
    # 暂停的桶停用含它的查法；已领（drawn/submitted）签原样保留，仍可凭原签回单。
    state = _snapshot_state(db, row)
    enabled = state['_enabled']
    scenario_masks = state['_scenario_masks']
    all_methods = state['_method_masks']
    generation = row['generation'] + 1
    if remaining and enabled:
        plans = enumerate_plans(remaining, enabled, scenario_masks)
        remaining_budget = (row['total_budget_g'] - state['sunk_g']) if row['total_budget_g'] else None
        affordable = best_for_cap(plans, remaining_budget) if remaining_budget is not None else None
        chosen = affordable or plans[0]
        over_budget = affordable is None and remaining_budget is not None
        _rewrite_available(db, row['ledger_id'], chosen, state['_enabled_full'], available_numbers)
    elif remaining:
        # 没有可用查法：余签保留签位但不指派，停止领签。
        _rewrite_unassigned(db, row['ledger_id'], available_numbers)
        over_budget = False
    else:
        over_budget = False
    db.execute('UPDATE inspection_ledger SET generation=? WHERE ledger_id=?',
               (generation, row['ledger_id']))
    refreshed = _snapshot_state(db, row)
    enabled_names = {item['name'] for item in enabled}
    return {'suspended': True, 'ledger': row['ledger_id'], 'bin': bin_name,
            'generation': generation,
            'disabled_methods': sorted(item['name'] for item in all_methods
                                       if item['name'] not in enabled_names),
            'remaining_slips': refreshed['remaining_slips'],
            'guarantee': refreshed['guarantee'],
            'total_planned_g': refreshed['total_planned_g'],
            'over_budget': over_budget,
            'stopped': not enabled}


def snapshot(db, data):
    row = _ledger_row(db, identifier(data['ledger_id'], 'ledger_id'))
    return public_snapshot(_snapshot_state(db, row))


class RandomSource:
    """可注入种子的抽签随机源；不传种子时用系统熵，测试里可给确定序列。"""

    def __init__(self, seed=None):
        import random
        self._random = random.Random(seed)

    def range(self, stop):
        return self._random.randrange(stop)
