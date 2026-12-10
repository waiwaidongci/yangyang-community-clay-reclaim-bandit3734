"""抽检簿领域规则与端到端动作回归测试。"""
import threading
import time
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from service.application import Application
from service.domain import inspection_book as ib
from service.domain import workflow
from service.errors import ServiceError


TWO_BINS = {
    'bins': ['jia', 'yi'],
    'scenarios': [{'name': 'jia_dirty', 'dirty_bins': ['jia']},
                  {'name': 'yi_dirty', 'dirty_bins': ['yi']}],
    'methods': [{'name': 'check_jia', 'bins': ['jia'], 'cost_g': 1},
                {'name': 'check_yi', 'bins': ['yi'], 'cost_g': 3}],
}


def make_app():
    directory = TemporaryDirectory()
    path = Path(directory.name) / 'ledger.db'
    app = Application(path, workflow.configure, workflow.ACTIONS, workflow.REPLAY_ACTIONS)
    return app, directory


class LedgerTestBase(unittest.TestCase):
    def setUp(self):
        self.app, self.directory = make_app()
        self.addCleanup(self.directory.cleanup)

    def invoke(self, action, data):
        return self.app.dispatch(action, data)[0]

    def open(self, ledger='batch-1', **overrides):
        data = {'ledger_id': ledger, 'at': 100, **TWO_BINS, **overrides}
        return self.invoke('open-inspection-ledger', data)


class OptimizerTests(unittest.TestCase):
    def test_combinations_cover_all_allocations(self):
        self.assertEqual(sorted(ib.compositions(2, 2)), [(0, 2), (1, 1), (2, 0)])
        self.assertEqual(len(list(ib.compositions(6, 12))), 6188)
        self.assertEqual(sum(next(iter(ib.compositions(6, 12)))), 12)

    def test_unconstrained_two_bucket_book_is_fair_six_six(self):
        _, scenarios, methods, masks = ib.validate_spec(TWO_BINS)
        plans = ib.enumerate_plans(12, masks, scenarios)
        top = plans[0]
        self.assertEqual(top['allocation'], (6, 6))
        self.assertEqual(top['guarantee'], 6)
        self.assertEqual(top['cost_g'], 24)
        self.assertEqual(describe(top)['weakest'], ['jia_dirty', 'yi_dirty'])

    def test_method_detects_every_scenario_whose_dirty_bin_it_lists(self):
        # 一只桶同时列在三种污染情形里：查它的签对三种情形都作数。
        spec = {
            'bins': ['shared', 'other'],
            'scenarios': [{'name': 's1', 'dirty_bins': ['shared']},
                          {'name': 's2', 'dirty_bins': ['shared', 'other']},
                          {'name': 's3', 'dirty_bins': ['shared']}],
            'methods': [{'name': 'm1', 'bins': ['shared'], 'cost_g': 1},
                        {'name': 'm2', 'bins': ['other'], 'cost_g': 1}],
        }
        _, scenarios, methods, masks = ib.validate_spec(spec)
        plan = ib.evaluate((4, 8), masks, scenarios)
        self.assertEqual(plan['coverage'], [4, 12, 4])
        self.assertEqual(plan['guarantee'], 4)

    def test_compromise_prefers_fewer_missing_slips_then_less_excess(self):
        _, scenarios, methods, masks = ib.validate_spec(TWO_BINS)
        plans = ib.enumerate_plans(12, masks, scenarios)
        chosen, frontier = ib.compromise_plans(plans, target_guarantee=6, total_budget=12, sunk_g=0)
        # 保 6 签只能 6/6，损 24 克：缺 0 签、超 12 克，优于全甲的缺 6 签。
        self.assertEqual(chosen['allocation'], (6, 6))
        self.assertEqual((chosen['deficit'], chosen['excess']), (0, 12))
        # 帕累托前沿从“缺0超12”一路到“缺6超0”，两两不支配。
        self.assertEqual([(row['deficit'], row['excess']) for row in frontier],
                         [(0, 12), (1, 10), (2, 8), (3, 6), (4, 4), (5, 2), (6, 0)])

    def test_feasible_target_is_met_without_excess(self):
        _, scenarios, methods, masks = ib.validate_spec(TWO_BINS)
        plans = ib.enumerate_plans(12, masks, scenarios)
        chosen, _ = ib.compromise_plans(plans, target_guarantee=3, total_budget=24, sunk_g=0)
        self.assertEqual(chosen['deficit'], 0)
        self.assertEqual(chosen['excess'], 0)
        self.assertEqual(chosen['guarantee'], 3)

    def test_validation_rejects_duplicates_and_uncoverable_bins(self):
        with self.assertRaises(ValueError):
            ib.validate_spec({**TWO_BINS, 'bins': ['jia', 'jia']})
        bad = {**TWO_BINS, 'methods': [{'name': 'only_jia', 'bins': ['jia'], 'cost_g': 1}]}
        with self.assertRaises(ValueError):
            ib.validate_spec(bad)
        with self.assertRaises(ValueError):
            ib.validate_spec({'bins': ['a', 'b'], 'scenarios': [],
                              'methods': [{'name': 'm', 'bins': ['a', 'b'], 'cost_g': 1}]})


def describe(plan):
    _, scenarios, methods, _ = ib.validate_spec(TWO_BINS)
    return ib.describe_plan(plan, methods, scenarios)


class LedgerActionTests(LedgerTestBase):
    def test_open_book_is_idempotent_and_rejects_changed_spec(self):
        first = self.open()
        self.assertTrue(first['opened'])
        again = self.open()
        self.assertFalse(again['opened'])
        changed = {**TWO_BINS, 'methods': [{'name': 'check_jia', 'bins': ['jia'], 'cost_g': 2},
                                           {'name': 'check_yi', 'bins': ['yi'], 'cost_g': 3}]}
        with self.assertRaises(ServiceError) as raised:
            self.open(**changed)
        self.assertEqual(raised.exception.code, 'inspection_ledger_changed')

    def test_default_open_balances_two_equal_bins_six_six(self):
        result = self.open()
        self.assertEqual(result['plan']['allocation'], [6, 6])
        snapshot = self.invoke('read-inspection-ledger', {'ledger_id': 'batch-1'})
        counts = {'jia': 0, 'yi': 0}
        for slip in snapshot['slips']:
            for name in slip['bins']:
                counts[name] += 1
        self.assertEqual(counts, {'jia': 6, 'yi': 6})
        self.assertEqual(snapshot['remaining_slips'], 12)
        self.assertEqual(snapshot['guarantee'], 6)

    def test_budget_table_marks_unfillable_caps_and_reports_weakest(self):
        self.open()
        table = self.invoke('inspection-budget-table', {'ledger_id': 'batch-1'})
        # 最便宜的整本（全甲）也要 12 克：0..11 克都填不满。
        self.assertEqual(table['minimum_full_cap_g'], 12)
        unfillable = [level for level in table['levels'] if not level['fillable']]
        self.assertEqual([level['cap_g'] for level in unfillable], list(range(0, 12)))
        at_12 = next(level for level in table['levels'] if level['cap_g'] == 12)
        self.assertEqual(at_12['guarantee'], 0)
        self.assertEqual(at_12['weakest'], ['yi_dirty'])
        at_24 = next(level for level in table['levels'] if level['cap_g'] == 24)
        self.assertEqual(at_24['guarantee'], 6)
        # 每档都给出可复现的填法，且成本不超档。
        for level in table['levels']:
            if level['fillable']:
                self.assertLessEqual(level['plan']['cost_g'], level['cap_g'])
                self.assertEqual(sum(level['plan']['allocation']), 12)

    def test_apply_plan_records_deficit_and_excess_when_target_infeasible(self):
        self.open()
        result = self.invoke('apply-inspection-plan',
                             {'ledger_id': 'batch-1', 'target_guarantee': 6, 'total_budget_g': 12})
        self.assertFalse(result['feasible'])
        self.assertEqual(result['deficit'], 0)
        self.assertEqual(result['excess_g'], 12)
        self.assertEqual(result['plan']['allocation'], [6, 6])

    def test_zero_target_defaults_to_max_guarantee(self):
        self.open()
        result = self.invoke('apply-inspection-plan',
                             {'ledger_id': 'batch-1', 'target_guarantee': 0, 'total_budget_g': 40})
        self.assertEqual(result['plan']['allocation'], [6, 6])
        self.assertEqual(result['plan']['guarantee'], 6)
        planned = self.invoke('plan-inspection-ledger', {'ledger_id': 'batch-1'})
        self.assertEqual(planned['target_guarantee'], 6)
        self.assertEqual(planned['plan']['guarantee'], 6)

    def test_apply_plan_rejected_after_slips_drawn(self):
        self.open()
        workflow.LEDGER_RNG = ib.RandomSource(1)
        self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 101})
        with self.assertRaises(ServiceError) as raised:
            self.invoke('apply-inspection-plan',
                        {'ledger_id': 'batch-1', 'target_guarantee': 4, 'total_budget_g': 20})
        self.assertEqual(raised.exception.code, 'inspection_slips_already_drawn')

    def test_draw_and_receipt_keep_original_bins_and_cost(self):
        self.open()
        workflow.LEDGER_RNG = ib.RandomSource(3)
        first = self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 101})
        self.assertEqual(first['status'], 'drawn')
        # 同一未用签号不会被再次摸到；十二签各摸到一次。
        numbers = [first['slip_no']]
        for _ in range(11):
            numbers.append(self.invoke('draw-inspection-slip',
                                       {'ledger_id': 'batch-1', 'at': 102})['slip_no'])
        self.assertEqual(sorted(numbers), list(range(1, 13)))
        with self.assertRaises(ServiceError) as raised:
            self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 103})
        self.assertEqual(raised.exception.code, 'no_slip_available')
        receipt = self.invoke('submit-inspection-receipt',
                              {'ledger_id': 'batch-1', 'slip_no': first['slip_no'],
                               'receipt_id': 'rc-1', 'at': 110})
        self.assertTrue(receipt['recorded'])
        self.assertEqual(receipt['bins'], first['bins'])
        self.assertEqual(receipt['cost_g'], first['cost_g'])
        # 同签同回单幂等，换号冲突。
        replay = self.invoke('submit-inspection-receipt',
                             {'ledger_id': 'batch-1', 'slip_no': first['slip_no'],
                              'receipt_id': 'rc-1', 'at': 110})
        self.assertFalse(replay['recorded'])
        with self.assertRaises(ServiceError) as raised:
            self.invoke('submit-inspection-receipt',
                        {'ledger_id': 'batch-1', 'slip_no': first['slip_no'],
                         'receipt_id': 'rc-2', 'at': 111})
        self.assertEqual(raised.exception.code, 'receipt_clash')

    def test_suspension_disables_method_but_keeps_drawn_slip_receipt_valid(self):
        self.open(target_guarantee=6, total_budget_g=24)
        workflow.LEDGER_RNG = ib.RandomSource(5)
        drawn = [self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 101 + i})
                 for i in range(3)]
        jia_slip = next(slip for slip in drawn if slip['method'] == 'check_jia')
        result = self.invoke('suspend-reclaim-bin',
                             {'ledger_id': 'batch-1', 'bin': 'jia', 'at': 120})
        self.assertTrue(result['suspended'])
        self.assertEqual(result['disabled_methods'], ['check_jia'])
        snapshot = self.invoke('read-inspection-ledger', {'ledger_id': 'batch-1'})
        # 余签 9 张全部改用乙桶；已领签的桶号/实耗原样保留。
        self.assertTrue(all(slip['method'] in (None, 'check_yi') for slip in snapshot['slips']
                            if slip['status'] == 'available'))
        self.assertEqual(snapshot['remaining_slips'], 9)
        jia_view = next(slip for slip in snapshot['slips'] if slip['slip_no'] == jia_slip['slip_no'])
        self.assertEqual(jia_view['bins'], ['jia'])
        self.assertEqual(jia_view['cost_g'], 1)
        receipt = self.invoke('submit-inspection-receipt',
                              {'ledger_id': 'batch-1', 'slip_no': jia_slip['slip_no'],
                               'receipt_id': 'late-1', 'at': 130})
        self.assertTrue(receipt['recorded'])
        self.assertEqual(receipt['bins'], ['jia'])
        # 原报污染情形仍逐种核对，甲情形已无签可检，明确报 0。
        coverage = {row['scenario']: row['detectable_remaining_slips'] for row in snapshot['coverage']}
        self.assertEqual(coverage, {'jia_dirty': 0, 'yi_dirty': 9})

    def test_full_suspension_stops_drawing_and_leaves_unassigned_slips(self):
        self.open()
        self.invoke('suspend-reclaim-bin', {'ledger_id': 'batch-1', 'bin': 'jia', 'at': 120})
        self.invoke('suspend-reclaim-bin', {'ledger_id': 'batch-1', 'bin': 'yi', 'at': 121})
        snapshot = self.invoke('read-inspection-ledger', {'ledger_id': 'batch-1'})
        self.assertTrue(all(slip['method'] is None for slip in snapshot['slips']))
        with self.assertRaises(ServiceError) as raised:
            self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 122})
        self.assertEqual(raised.exception.code, 'no_enabled_method')
        plan = self.invoke('plan-inspection-ledger', {'ledger_id': 'batch-1'})
        self.assertEqual(plan['reason'], 'no_enabled_method')

    def test_sunk_grams_count_used_clay_and_guarantee_only_counts_remaining(self):
        self.open(target_guarantee=6, total_budget_g=24)
        workflow.LEDGER_RNG = ib.RandomSource(9)
        for _ in range(4):
            self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 101})
        snapshot = self.invoke('read-inspection-ledger', {'ledger_id': 'batch-1'})
        self.assertEqual(snapshot['used_slips'], 4)
        self.assertEqual(snapshot['remaining_slips'], 8)
        self.assertEqual(snapshot['sunk_g'], sum(slip['cost_g'] for slip in snapshot['slips']
                                                 if slip['status'] == 'drawn'))
        # 新一轮保底只看尚余签。
        self.assertLessEqual(snapshot['guarantee'], 8)
        table = self.invoke('inspection-budget-table', {'ledger_id': 'batch-1'})
        self.assertEqual(table['sunk_g'], snapshot['sunk_g'])
        for level in table['levels']:
            if level['fillable']:
                self.assertEqual(level['plan'] and sum(level['plan']['allocation']), 8)

    def test_repeated_reads_never_mutate_issued_slips(self):
        self.open()
        workflow.LEDGER_RNG = ib.RandomSource(2)
        drawn = self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 101})
        before = self.invoke('read-inspection-ledger', {'ledger_id': 'batch-1'})
        for _ in range(10):
            again = self.invoke('read-inspection-ledger', {'ledger_id': 'batch-1'})
            self.assertEqual(again['slips'], before['slips'])
        still = next(slip for slip in again['slips'] if slip['slip_no'] == drawn['slip_no'])
        self.assertEqual(still['status'], 'drawn')


    def test_maximum_scale_eight_bins_eight_scenarios_six_methods(self):
        bins = [f'b{i}' for i in range(8)]
        spec = {
            'bins': bins,
            'scenarios': [{'name': f's{i}', 'dirty_bins': [bins[i], bins[(i + 1) % 8]]} for i in range(8)],
            'methods': [{'name': f'm{i}', 'bins': [bins[i], bins[(i + 2) % 8]], 'cost_g': 1 + (i % 5)}
                        for i in range(6)],
        }
        result = self.invoke('open-inspection-ledger', {'ledger_id': 'max', 'at': 1, **spec})
        self.assertTrue(result['opened'])
        self.assertEqual(sum(result['plan']['allocation']), 12)
        table = self.invoke('inspection-budget-table', {'ledger_id': 'max'})
        self.assertTrue(table['levels'])
        snapshot = self.invoke('read-inspection-ledger', {'ledger_id': 'max'})
        self.assertEqual(len(snapshot['bins']), 8)
        self.assertEqual(len(snapshot['coverage']), 8)


class ConcurrencyTests(LedgerTestBase):
    def test_two_workers_forty_readbacks_are_consistent_and_fast(self):
        self.open(target_guarantee=6, total_budget_g=24)
        workflow.LEDGER_RNG = ib.RandomSource(11)
        for _ in range(3):
            self.invoke('draw-inspection-slip', {'ledger_id': 'batch-1', 'at': 101})
        barrier = threading.Barrier(2)
        durations = []
        snapshots = []
        lock = threading.Lock()

        def worker():
            barrier.wait()
            local = []
            for _ in range(20):
                start = time.perf_counter()
                snap = self.invoke('read-inspection-ledger', {'ledger_id': 'batch-1'})
                local.append((time.perf_counter() - start, snap))
            with lock:
                durations.extend(item[0] for item in local)
                snapshots.extend(item[1] for item in local)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(durations), 40)
        within_80ms = sum(duration <= 0.08 for duration in durations)
        self.assertGreaterEqual(within_80ms, 38)
        baseline = {key: value for key, value in snapshots[0].items() if key != 'slips'}
        for snap in snapshots:
            self.assertEqual({k: v for k, v in snap.items() if k != 'slips'}, baseline)
            self.assertEqual(snap['slips'], snapshots[0]['slips'])

    def test_concurrent_draws_issue_distinct_unused_slip_numbers(self):
        self.open()
        workflow.LEDGER_RNG = ib.RandomSource(None)
        errors = []
        results = []
        lock = threading.Lock()
        barrier = threading.Barrier(4)

        def draw():
            barrier.wait()
            try:
                for _ in range(3):
                    slip = self.invoke('draw-inspection-slip',
                                       {'ledger_id': 'batch-1', 'at': 200})
                    with lock:
                        results.append(slip['slip_no'])
            except ServiceError as exc:
                with lock:
                    errors.append(exc.code)

        threads = [threading.Thread(target=draw) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertFalse(errors)
        self.assertEqual(sorted(results), list(range(1, 13)))


if __name__ == '__main__':
    unittest.main()
