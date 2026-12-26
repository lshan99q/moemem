/** Error type mapped to HTTP responses by src/http.js. */
export class ApiError extends Error {
  /**
   * @param {number} status HTTP status code
   * @param {string} message user-visible message
   * @param {object} [extra] optional extra fields merged into the error body
   */
  constructor(status, message, extra) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.extra = extra;
  }
}

export function isApiError(error) {
  return error instanceof ApiError || (error && typeof error === 'object' && Number.isInteger(error.status) && typeof error.message === 'string' && error.name === 'ApiError');
}
