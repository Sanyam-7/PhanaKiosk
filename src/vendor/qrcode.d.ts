// Types for the vendored QR encoder (src/vendor/qrcode.js)
export declare class QRCode {
  constructor(typeNumber: number, errorCorrectLevel: number)
  addData(data: string): void
  make(): void
  getModuleCount(): number
  isDark(row: number, col: number): boolean
}
export declare const QRErrorCorrectLevel: { L: number; M: number; Q: number; H: number }
