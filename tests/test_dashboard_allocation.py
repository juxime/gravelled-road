import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import darkchess_shared_dashboard_feed as feed

class DashboardAllocationTests(unittest.TestCase):
    def test_pending_overrides_active_status_without_changing_counts_or_paused_workers(self):
        allocation=dict(state='PENDING',reason='Reserved for maintenance')
        for status in ('training','pretraining'):
            worker=dict(status=status,steps=123,metrics={'SPS':54339},pausedByUser=False)
            feed.apply_allocation(worker,allocation)
            self.assertEqual(worker['status'],'queued');self.assertEqual(worker['steps'],123)
            self.assertEqual(worker['metrics']['SPS'],0);self.assertEqual(worker['lastReportedStatus'],status)
            self.assertEqual(worker['queueReason'],'Reserved for maintenance')
        paused=dict(status='paused',pausedByUser=True,metrics={'SPS':0})
        feed.apply_allocation(paused,allocation);self.assertEqual(paused['status'],'paused')
        active=dict(status='training',metrics={'SPS':10})
        feed.apply_allocation(active,dict(state='RUNNING',reason='node'))
        self.assertEqual(active['status'],'training');self.assertEqual(active['metrics']['SPS'],10)

    def test_scheduler_failure_does_not_fabricate_a_queue_state(self):
        with patch.object(feed.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='PENDING|Reserved for maintenance\n')):
            self.assertEqual(feed.allocation_status({'reconstruction':{'job':'123'}}),dict(state='PENDING',reason='Reserved for maintenance'))
        with patch.object(feed.subprocess,'run',side_effect=OSError):
            self.assertIsNone(feed.allocation_status({'reconstruction':{'job':'123'}}))
        with patch.object(feed.subprocess,'run') as run:
            self.assertIsNone(feed.allocation_status({'reconstruction':{'job':'invalid'}}));run.assert_not_called()

if __name__=='__main__':unittest.main()
