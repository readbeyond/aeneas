#!/usr/bin/env python
# coding=utf-8

# aeneas is a Python/C library and a set of tools
# to automagically synchronize audio and text (aka forced alignment)
#
# Copyright (C) 2012-2013, Alberto Pettarin (www.albertopettarin.it)
# Copyright (C) 2013-2015, ReadBeyond Srl   (www.readbeyond.it)
# Copyright (C) 2015-2018, Alberto Pettarin (www.albertopettarin.it)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import unittest

import numpy

from aeneas.audiofile import AudioFile
from aeneas.language import Language
from aeneas.runtimeconfiguration import RuntimeConfiguration
from aeneas.textfile import TextFile
from aeneas.textfile import TextFragment
from aeneas.ttswrappers.basettswrapper import BaseTTSWrapper
from aeneas.wavfile import write as scipywavwrite
import aeneas.globalfunctions as gf


class OneSecondTTSWrapper(BaseTTSWrapper):
    """ A fake TTS engine, saying each fragment in one second, at 22050 Hz """

    LANGUAGE_TO_VOICE_CODE = {Language.ENG: Language.ENG}
    DEFAULT_LANGUAGE = Language.ENG
    OUTPUT_AUDIO_FORMAT = ("pcm_s16le", 1, 22050)
    HAS_PYTHON_CALL = True

    def _synthesize_single_python_helper(self, text, voice_code, output_file_path=None, return_audio_data=True):
        handler, path = (None, output_file_path) if output_file_path is not None else gf.tmp_file(suffix=u".wav")
        scipywavwrite(path, 22050, numpy.zeros(22050, dtype="int16"))
        ret = self._read_audio_data(path)
        if output_file_path is None:
            gf.delete_file(handler, path)
        return ret


class TestBaseTTSWrapperSampleRate(unittest.TestCase):

    def test_output_length(self):
        # the output file must be as long as the synthesized fragments
        # even if the TTS engine has another sample rate than aeneas (issue #260)
        for sample_rate in [16000, 22050, 44100]:
            for cache in [True, False]:
                rconf = RuntimeConfiguration()
                rconf[RuntimeConfiguration.FFMPEG_SAMPLE_RATE] = sample_rate
                rconf[RuntimeConfiguration.TTS_CACHE] = cache
                text_file = TextFile()
                for line in [u"One", u"Two", u"One"]:
                    text_file.add_fragment(TextFragment(language=Language.ENG, lines=[line], filtered_lines=[line]))
                handler, path = gf.tmp_file(suffix=u".wav")
                tts_engine = OneSecondTTSWrapper(rconf=rconf)
                anchors, total_time, num_chars = tts_engine.synthesize_multiple(text_file, path)
                audio_file = AudioFile(path)
                audio_file.read_samples_from_file()
                tts_engine.clear_cache()
                gf.delete_file(handler, path)
                self.assertAlmostEqual(float(total_time), 3.0, places=2)
                self.assertAlmostEqual(float(audio_file.audio_length), 3.0, places=2)


if __name__ == "__main__":
    unittest.main()
