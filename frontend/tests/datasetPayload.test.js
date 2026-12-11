import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Chess } from 'chess.js';
import { datasetPayload } from '../src/datasetPayload.js';

test('datasetPayload sends the position before the move', () => {
  const chess = new Chess();
  const startFen = chess.fen();
  const payload = datasetPayload(chess.move({ from: 'e2', to: 'e4' }));
  assert.equal(payload.fen, startFen);
  assert.equal(payload.move, 'e2e4');
});

test('datasetPayload keeps the promotion piece in the uci move', () => {
  const chess = new Chess('5k2/4P3/8/8/8/8/8/4K3 w - - 0 1');
  const payload = datasetPayload(chess.move({ from: 'e7', to: 'e8', promotion: 'n' }));
  assert.equal(payload.move, 'e7e8n');
});

test('datasetPayload refuses incomplete moves', () => {
  const move = { before: 'start', from: 'e2', to: 'e4' };
  assert.equal(datasetPayload(null), null);
  assert.equal(datasetPayload(undefined), null);
  assert.equal(datasetPayload({ from: 'e2', to: 'e4' }), null);
  assert.equal(datasetPayload({ ...move, before: null }), null);
  assert.equal(datasetPayload({ ...move, from: '' }), null);
  assert.equal(datasetPayload({ ...move, to: undefined }), null);
});
