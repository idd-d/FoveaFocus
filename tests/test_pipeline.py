import signal
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from foveafocus.config import BACKEND, DECODE
from foveafocus.core import crop_zoom
from foveafocus.core.common import image_item
from foveafocus.core.prompts import point_messages
from foveafocus.core.serving import managed_servers
from foveafocus.core.views import build_view, inverse_point
from foveafocus.data.records import read
from foveafocus.data.transport import make_sender


class GeometryTest(unittest.TestCase):
    def test_crop_at_bottom_right_uses_viewport_bounds(self):
        original_size, viewport_size = (3840, 1080), (3836, 1092)
        box = crop_zoom.crop_region((3835, 1091), viewport_size, .30)
        _, zoom = crop_zoom.crop_and_upsample(box, Image.new('RGB', viewport_size))
        click = crop_zoom.parse_click(
            '<tool_call>{"arguments":{"coordinate":[999,999]}}</tool_call>',
            viewport_size,
        )
        projected = crop_zoom.project_click(click, box, zoom, viewport_size)
        self.assertEqual(projected, [3835, 1091])
        original = crop_zoom.project_viewport(projected, original_size, viewport_size)
        self.assertGreater(original[1], 1079)
        self.assertLess(original[1], original_size[1])

    def test_localization_prompt_uses_backend_coordinates(self):
        message = point_messages(Image.new('RGB', (960, 320)), 'Click the icon.')
        if BACKEND == 'uitars':
            from foveafocus.core.ui_tars import norm1000, point_prompt
            self.assertEqual([m['role'] for m in message], ['user'])
            self.assertEqual(message[0]['content'][1]['text'], point_prompt('Click the icon.'))
            self.assertEqual(norm1000("Action: click(start_box='(504,252)')", (1000,500)), [500.,500.])
            return
        if BACKEND == 'gpt':
            from foveafocus.core.gpt import SYSTEM, canonical_point, parse_point, point_prompt
            self.assertEqual([m['role'] for m in message], ['system', 'user'])
            self.assertEqual(message[0]['content'], SYSTEM)
            self.assertEqual(message[1]['content'][1]['text'], point_prompt('Click the icon.'))
            self.assertEqual(parse_point('Note: target icon\n{"x": 500, "y": 250}'), [500., 250.])
            self.assertIn('[500.0, 250.0]', canonical_point('{"x": 500, "y": 250}'))
            return
        system = message[0]['content'][0]['text']
        self.assertIn("The screen's resolution is 1000x1000.", system)

    def test_density_transform_round_trip(self):
        image = Image.new('RGB', (384, 256))
        point = [103.5, 210.25]
        _, meta = build_view(image, 'density_warp', 0, 'sample', points_px=[point],
                             density_parameters=(24., .16))
        norm = [1000 * np.interp(p / d, meta[axis + '_knots'], meta[axis + '_cdf'])
                for p, d, axis in zip(point, image.size, ('x', 'y'))]
        np.testing.assert_allclose(inverse_point(norm, meta), point, rtol=0, atol=1e-10)


class RecoveryTest(unittest.TestCase):
    def test_failed_requests_stay_retryable(self):
        answer = SimpleNamespace(message=SimpleNamespace(content='valid response'), finish_reason='stop')
        response = SimpleNamespace(choices=[answer], usage=None)
        create = Mock(side_effect=[TimeoutError(), TimeoutError(), response])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        sender = make_sender(client, dict(DECODE, fingerprint='test', transport_attempts=2))
        messages = [{'role': 'user', 'content': [image_item(Image.new('RGB', (32, 32)))]}]

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with self.assertRaises(RuntimeError):
                sender(messages, {'stage': 'zoom'}, folder)
            self.assertFalse((folder / 'response.json').exists())
            self.assertEqual(len(read(folder / 'attempts.json')['attempts']), 2)
            result = sender(messages, {'stage': 'zoom'}, folder)
            self.assertEqual(result['network_calls'], 3)
            self.assertEqual(result['new_network_calls'], 1)
            self.assertEqual(result['error_types'], ['TimeoutError', 'TimeoutError'])
            resumed = sender(messages, {'stage': 'zoom'}, folder)
            self.assertTrue(resumed['cache_hit'])
            self.assertEqual(resumed['new_network_calls'], 0)
            self.assertEqual(create.call_count, 3)

    def test_partial_service_start_cleans_up_owned_process(self):
        process = Mock(pid=9876)
        process.poll.return_value = None
        package = 'foveafocus.core.serving'
        with (
            TemporaryDirectory() as directory,
            patch.dict('os.environ', {'FOVEAFOCUS_GPU_LOCK_DIR': directory}),
            patch(package + '.subprocess.check_output', return_value='0, 0\n1, 0'),
            patch(package + '.subprocess.Popen', side_effect=[process, OSError('start failed')]) as start,
            patch(package + '.os.killpg') as stop,
        ):
            with self.assertRaisesRegex(OSError, 'start failed'):
                with managed_servers([0, 1], Path(directory), 9500):
                    self.fail('The second service should fail during startup')
            stop.assert_called_once_with(9876, signal.SIGTERM)
            process.wait.assert_called_once_with(timeout=20)
            first, second = [call.kwargs['env'] for call in start.call_args_list]
            for name in ('VLLM_PORT', 'MASTER_PORT'):
                self.assertGreaterEqual(int(second[name]) - int(first[name]), 32)


if __name__ == '__main__':
    unittest.main()
