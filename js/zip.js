/* ImgCull — minimal store-only ZIP writer (no compression, no dependencies).
 *
 * Used as the fallback for "Move to folder…" in browsers without the
 * File System Access API: the selected photos are packed into a .zip and
 * downloaded instead of being written to a directory.  JPEG / RAW files are
 * already compressed, so STORE entries cost nothing over DEFLATE.
 *
 * window.makeZip(entries, onProgress) -> Promise<Blob>
 *   entries: [{ name: "sub/dir/file.jpg", file: File|Blob, lastModified: ms }]
 *   onProgress: optional (doneCount, totalCount) => void
 */
"use strict";

window.makeZip = (function () {
  // CRC-32 (IEEE 802.3), table-driven.
  const CRC_TABLE = (function () {
    const table = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      table[n] = c >>> 0;
    }
    return table;
  })();

  function crc32(buf, seed) {
    let c = (seed ^ -1) >>> 0;
    for (let i = 0; i < buf.length; i++) {
      c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ -1) >>> 0;
  }

  function dosDateTime(ms) {
    const d = ms ? new Date(ms) : new Date();
    const time = ((d.getHours() & 0x1f) << 11) |
                 ((d.getMinutes() & 0x3f) << 5) |
                 ((d.getSeconds() >> 1) & 0x1f);
    const date = (((d.getFullYear() - 1980) & 0x7f) << 9) |
                 (((d.getMonth() + 1) & 0x0f) << 5) |
                 (d.getDate() & 0x1f);
    return { time, date };
  }

  const enc = new TextEncoder();

  async function makeZip(entries, onProgress) {
    if (!entries.length) throw new Error("nothing to zip");
    const chunks = [];          // local file records, in order
    const central = [];         // central directory records
    let offset = 0;

    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      const nameBytes = enc.encode(entry.name);
      if (nameBytes.length > 0xffff) throw new Error("path too long: " + entry.name);

      const data = new Uint8Array(await entry.file.arrayBuffer());
      const crc = crc32(data, 0);
      const { time, date } = dosDateTime(entry.lastModified);
      const size = data.length;

      if (offset + size > 0xfffffffe) throw new Error("archive would exceed 4 GB");

      const local = new Uint8Array(30 + nameBytes.length);
      const lv = new DataView(local.buffer);
      lv.setUint32(0, 0x04034b50, true);   // local file header signature
      lv.setUint16(4, 20, true);           // version needed
      lv.setUint16(6, 0x0800, true);       // flags: UTF-8 names
      lv.setUint16(8, 0, true);            // method: STORE
      lv.setUint16(10, time, true);
      lv.setUint16(12, date, true);
      lv.setUint32(14, crc, true);
      lv.setUint32(18, size, true);
      lv.setUint32(22, size, true);
      lv.setUint16(26, nameBytes.length, true);
      lv.setUint16(28, 0, true);           // extra length
      local.set(nameBytes, 30);

      chunks.push(local, data);

      const cd = new Uint8Array(46 + nameBytes.length);
      const cv = new DataView(cd.buffer);
      cv.setUint32(0, 0x02014b50, true);   // central directory signature
      cv.setUint16(4, 20, true);           // version made by
      cv.setUint16(6, 20, true);           // version needed
      cv.setUint16(8, 0x0800, true);
      cv.setUint16(10, 0, true);
      cv.setUint16(12, time, true);
      cv.setUint16(14, date, true);
      cv.setUint32(16, crc, true);
      cv.setUint32(20, size, true);
      cv.setUint32(24, size, true);
      cv.setUint16(28, nameBytes.length, true);
      // extra/comment/disk/attrs stay 0
      cv.setUint32(42, offset, true);       // local header offset
      cd.set(nameBytes, 46);
      central.push(cd);

      offset += local.length + size;
      if (onProgress) onProgress(i + 1, entries.length);
    }

    const centralSize = central.reduce((n, c) => n + c.length, 0);
    const eocd = new Uint8Array(22);
    const ev = new DataView(eocd.buffer);
    ev.setUint32(0, 0x06054b50, true);     // end of central directory
    ev.setUint16(8, entries.length, true);
    ev.setUint16(10, entries.length, true);
    ev.setUint32(12, centralSize, true);
    ev.setUint32(16, offset, true);

    return new Blob([...chunks, ...central, eocd], { type: "application/zip" });
  }

  return makeZip;
})();
