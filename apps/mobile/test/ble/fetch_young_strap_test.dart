/// A strap with less history than the backfill window we ask for.
///
/// `FakeStrap` echoes the requested `since` as the round start, so it cannot
/// show this. A real strap answers from its first stored record: asked for 30
/// days ago, a three-day-old strap starts three days ago. When that first block
/// is all `0xFF`, the pager must cross it from where the device started; stepping
/// from the requested date re-fetches the same block until the round limit, and
/// with no sample stored there is no watermark, so every later sync repeats it.
///
/// Seen on hardware as "history round limit reached" with zero samples stored.
/// The device behaviour here is modelled from that report, not from captured
/// frames.
library;

import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:healthee/ble/fetch/activity_fetcher.dart';

/// Serves [stream] from [firstRecord], [roundMinutes] at a time.
class _YoungStrap {
  _YoungStrap({
    required this.firstRecord,
    required this.stream,
    required this.bytesPerMinute,
    required this.roundMinutes,
  }) {
    fetcher = ActivityFetcher(_onCommand);
  }

  final DateTime firstRecord;
  final Uint8List stream;
  final int bytesPerMinute;
  final int roundMinutes;
  late final ActivityFetcher fetcher;
  int rounds = 0;
  int _offset = 0;

  Future<void> _onCommand(List<int> command) async {
    if (command[0] == 0x01) {
      _start(Uint8List.fromList(command.sublist(2, 10)));
    } else if (command[0] == 0x02) {
      _send();
    }
  }

  int get _roundBytes {
    final left = stream.length - _offset;
    final full = roundMinutes * bytesPerMinute;
    return left < full ? left : full;
  }

  void _start(Uint8List t) {
    rounds++;
    final year = ByteData.sublistView(t).getUint16(0, Endian.little);
    final asked = DateTime(year, t[2], t[3], t[4], t[5]);
    final start = asked.isBefore(firstRecord) ? firstRecord : asked;
    final skipped = start.difference(firstRecord).inMinutes * bytesPerMinute;
    _offset = skipped > stream.length ? stream.length : skipped;
    final reply = Uint8List(14)
      ..setAll(0, <int>[0x10, 0x01, 0x01])
      ..setAll(9, <int>[start.month, start.day, start.hour, start.minute]);
    ByteData.sublistView(reply)
      ..setUint32(3, _roundBytes, Endian.little)
      ..setUint16(7, start.year, Endian.little);
    Future<void>(() => fetcher.onControl(reply));
  }

  void _send() {
    final end = _offset + _roundBytes;
    Future<void>(() {
      var counter = 0;
      for (var at = _offset; at < end; at += 16) {
        final stop = at + 16 < end ? at + 16 : end;
        fetcher.onData(
          Uint8List.fromList(<int>[counter++ & 0xFF, ...stream.sublist(at, stop)]),
        );
      }
      fetcher.onControl(Uint8List.fromList(<int>[0x10, 0x02, 0x01]));
    });
  }
}

void main() {
  final now = DateTime.now();
  final minute = DateTime(now.year, now.month, now.day, now.hour, now.minute);
  final firstRecord = minute.subtract(const Duration(hours: 5));
  final monthAgo = minute.subtract(const Duration(days: 30));

  for (final (code, metric, width, offset) in <(int, String, int, int)>[
    (0x01, 'hr', 8, 3),
    (0x13, 'stress', 1, 0),
  ]) {
    test('$metric is reached past a blank first block on a young strap', () async {
      // Two blank hours, then one reading at 02:00 after the first record.
      final stream = Uint8List(180 * width)..fillRange(0, 180 * width, 0xFF);
      stream[120 * width + offset] = 64;
      final strap = _YoungStrap(
        firstRecord: firstRecord,
        stream: stream,
        bytesPerMinute: width,
        roundMinutes: 60,
      );

      final samples = await strap.fetcher.fetchType(code, monthAgo, maxRounds: 400);

      final found = samples.where((s) => s.metric == metric).toList();
      expect(found, hasLength(1));
      expect(found.single.value, 64);
      expect(found.single.date, firstRecord.add(const Duration(hours: 2)));
      expect(strap.rounds, lessThan(10), reason: 'each blank round is crossed once');
    });
  }
}
