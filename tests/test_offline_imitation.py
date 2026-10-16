import json
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from pretrain_darkchess import Student, Native, losses, digest, IGNORE, OBS, ACTIONS


class OfflineImitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_round_trip_includes_head_and_sequence_carry(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'start.bin'
            torch.manual_seed(73)
            model = Student(hidden=8, layers=2, reconstruction=True)
            model.save_native(p)
            restored = Student(hidden=8, layers=2, reconstruction=True).load_native(p)
            q = Path(tmp)/'copy.bin'
            restored.save_native(q)
            self.assertEqual(digest(p), digest(q))
            self.assertEqual(digest(str(p)+'.recon'), digest(str(q)+'.recon'))
            observations = torch.randn(6, 1, OBS)
            all_logits, all_state, all_head = model(observations)
            first, state, first_head = restored(observations[:2])
            last, state, last_head = restored(observations[2:], state)
            torch.testing.assert_close(torch.cat([first, last]), all_logits)
            torch.testing.assert_close(torch.cat([first_head, last_head]), all_head)
            torch.testing.assert_close(state, all_state)

    def test_batched_projections_match_stepwise_outputs_states_and_gradients(self):
        torch.manual_seed(31)
        model = Student(hidden=8, layers=2, reconstruction=True)
        reference = copy.deepcopy(model)
        observations = torch.randn(7, 3, OBS, requires_grad=True)
        other_observations = observations.detach().clone().requires_grad_()
        initial = torch.randn(2, 3, 8, requires_grad=True)
        other_initial = initial.detach().clone().requires_grad_()
        actual = model(observations, initial)
        # Independent implementation of the original per-timestep recurrence.
        states = list(other_initial.unbind(0));features = []
        for obs in other_observations.unbind(0):
            x = reference.encoder(obs)
            for layer, projection in enumerate(reference.projections):
                z, gate, highway = projection(x).chunk(3, -1)
                candidate = torch.where(z >= 0, z+.5, z.sigmoid())
                states[layer] = states[layer]+gate.sigmoid()*(candidate-states[layer])
                x = highway.sigmoid()*states[layer]+(1-highway.sigmoid())*x
            features.append(x)
        features = torch.stack(features)
        expected = (reference.decoder(features)[..., :ACTIONS], torch.stack(states),
                    reference.reconstruction(features).reshape(7, 3, 64, 7))
        for a, b in zip(actual, expected):torch.testing.assert_close(a, b)
        sum(v.square().mean() for v in actual).backward()
        sum(v.square().mean() for v in expected).backward()
        torch.testing.assert_close(observations.grad, other_observations.grad)
        torch.testing.assert_close(initial.grad, other_initial.grad)
        for a, b in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(a.grad, b.grad)

    def test_auxiliary_targets_are_not_inputs_but_train_shared_recurrence(self):
        model = Student(hidden=8, layers=2, reconstruction=True)
        obs = torch.randn(4, 1, OBS)
        policy, state, head = model(obs)
        data = dict(teacher=torch.zeros(4, 1, dtype=torch.long),
            legal=torch.ones(4, 1, ACTIONS, dtype=torch.bool),
            board_targets=torch.ones(4, 1, 64, dtype=torch.long))
        _, auxiliary, _, _ = losses(policy, head, data)
        auxiliary.backward()
        self.assertGreater(float(model.encoder.weight.grad.norm()), 0)
        self.assertTrue(all(float(p.weight.grad.norm()) > 0 for p in model.projections))
        data['board_targets'].fill_(6)
        same_policy, _, _ = model(obs)
        torch.testing.assert_close(policy, same_policy)

    def test_loss_masks_actions_and_rejects_invalid_targets(self):
        logits = torch.zeros(1, 1, ACTIONS, requires_grad=True)
        data = dict(teacher=torch.tensor([[3]]), legal=torch.zeros(1, 1, ACTIONS, dtype=torch.bool))
        data['legal'][0, 0, [3, 5]] = True
        ce, _, n, masked = losses(logits, None, data)
        self.assertAlmostEqual(float(ce.detach()), np.log(2), places=6)
        self.assertEqual(n, 1)
        self.assertLess(float(masked[0, 0, 4].detach()), -1e8)
        data['teacher'][0, 0] = 4
        with self.assertRaisesRegex(ValueError, 'legal-action'):
            losses(logits, None, data)

    def test_fog_observations_and_labels_use_native_orientation(self):
        native = Native()
        game = native.lib.offline_new()
        try:
            white, targets = native.observe(game, 1)
            black, black_targets = native.observe(game, -1)
            self.assertEqual(white.shape, (899,))
            np.testing.assert_equal(white[:896], black[:896])
            np.testing.assert_equal(targets, black_targets)
            hidden = white[:896].reshape(64, 14)[:, 13] == 1
            np.testing.assert_equal(targets != IGNORE, hidden)
        finally:
            native.lib.offline_free(game)

    def test_forward_matches_native_cpu_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp/'reference.c'
            source.write_text('#include "ocean/darkchess/rules.h"\n#include "src/puffercpu.c"\n'
                'int main(int argc,char**argv){int sizes[]={DC_ACTIONS};'
                'Weights*w=load_weights(argv[1]);PufferNet*p=make_puffernet(w,1,DC_OBS_SIZE,8,2,sizes,1);'
                'FILE*f=fopen(argv[2],"rb");float obs[DC_OBS_SIZE];'
                'while(fread(obs,sizeof(float),DC_OBS_SIZE,f)==DC_OBS_SIZE){linear(p->encoder,obs);'
                'mingru(p->mingru,p->encoder->output);linear(p->decoder,p->mingru->output);'
                'fwrite(p->decoder->output,sizeof(float),DC_ACTIONS+1,stdout);}return 0;}')
            subprocess.run(['gcc','-O2','-march=native','-ffp-contract=off','-I.',str(source),'-lm',
                            '-o',str(tmp/'reference')],cwd=ROOT,check=True)
            model = Student(hidden=8, layers=2)
            weights = tmp/'weights.bin'
            model.save_native(weights)
            observations = np.random.default_rng(73).normal(size=(6,1,899)).astype(np.float32)
            observations.tofile(tmp/'observations.bin')
            result = subprocess.run([str(tmp/'reference'),str(weights),str(tmp/'observations.bin')],
                                    capture_output=True,check=True)
            native = np.frombuffer(result.stdout, np.float32).reshape(6, ACTIONS+1)[:,:ACTIONS]
            with torch.no_grad():
                predicted = model(torch.from_numpy(observations))[0][:,0].numpy()
            np.testing.assert_allclose(predicted, native, atol=3e-5, rtol=3e-5)


if __name__ == '__main__':
    unittest.main()
