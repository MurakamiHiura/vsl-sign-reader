/**
 * Hold-to-Commit word builder state machine for VSL fingerspelling.
 * Pure ES module with zero DOM dependencies.
 */
export class WordBuilder {
  /**
   * @param {object} [options]
   * @param {number} [options.holdMs=800] Duration a confident letter must be held before committing.
   * @param {number} [options.rearmNoHandMs=400] Continuous no-hand time required to unlock the last committed letter.
   * @param {number} [options.sameLetterCooldownMs=1200] Cooldown allowing intentional repeated letters (e.g. "OO").
   */
  constructor({
    holdMs = 800,
    rearmNoHandMs = 400,
    sameLetterCooldownMs = 1200,
  } = {}) {
    const parsedHold = Number(holdMs);
    const parsedRearm = Number(rearmNoHandMs);
    const parsedCooldown = Number(sameLetterCooldownMs);

    this.holdMs = Number.isFinite(parsedHold) && parsedHold > 0 ? parsedHold : 800;
    this.rearmNoHandMs =
      Number.isFinite(parsedRearm) && parsedRearm >= 0 ? parsedRearm : 400;
    this.sameLetterCooldownMs =
      Number.isFinite(parsedCooldown) && parsedCooldown >= 0
        ? parsedCooldown
        : 1200;

    this.rawText = "";
    this.candidate = null;
    this.candidateStartMs = null;
    this.lockedLetter = null;
    this.lastCommitMs = null;
    this.noHandSinceMs = null;
  }

  /**
   * Update the hold duration in milliseconds.
   * @param {number} holdMs
   */
  setHoldMs(holdMs) {
    const parsed = Number(holdMs);
    if (Number.isFinite(parsed) && parsed > 0) {
      this.holdMs = parsed;
    }
  }

  /**
   * Advance the state machine with the latest prediction frame.
   * @param {object} input
   * @param {string | null} input.letter
   * @param {boolean} input.uncertain
   * @param {boolean} input.handDetected
   * @param {number} input.nowMs
   * @returns {{ committedLetter: string | null, candidate: string | null, progress: number, statusText: string, rawText: string }}
   */
  update({ letter = null, uncertain = false, handDetected = false, nowMs = Date.now() } = {}) {
    const timeMs = Number.isFinite(Number(nowMs)) ? Number(nowMs) : Date.now();

    if (!handDetected) {
      this.candidate = null;
      this.candidateStartMs = null;

      if (this.noHandSinceMs === null) {
        this.noHandSinceMs = timeMs;
      }
      if (timeMs - this.noHandSinceMs >= this.rearmNoHandMs) {
        this.lockedLetter = null;
      }

      return {
        committedLetter: null,
        candidate: null,
        progress: 0,
        statusText: "Không thấy bàn tay",
        rawText: this.rawText,
      };
    }

    this.noHandSinceMs = null;

    if (uncertain || !letter) {
      this.candidate = null;
      this.candidateStartMs = null;

      return {
        committedLetter: null,
        candidate: null,
        progress: 0,
        statusText: "Không chắc chắn",
        rawText: this.rawText,
      };
    }

    if (this.lockedLetter !== null && letter === this.lockedLetter) {
      const elapsedSinceCommit =
        this.lastCommitMs === null ? 0 : Math.max(0, timeMs - this.lastCommitMs);

      if (elapsedSinceCommit < this.sameLetterCooldownMs) {
        this.candidate = null;
        this.candidateStartMs = null;

        return {
          committedLetter: null,
          candidate: null,
          progress: 0,
          statusText: "Đã chốt — đổi chữ hoặc hạ tay",
          rawText: this.rawText,
        };
      }

      // Cooldown elapsed: unlock to allow deliberate repeated letters (e.g. "OO").
      this.lockedLetter = null;
    }

    if (letter !== this.candidate) {
      this.candidate = letter;
      this.candidateStartMs = timeMs;

      return {
        committedLetter: null,
        candidate: this.candidate,
        progress: 0,
        statusText: `Đang giữ: ${this.candidate} (0%)`,
        rawText: this.rawText,
      };
    }

    const heldMs =
      this.candidateStartMs === null ? 0 : Math.max(0, timeMs - this.candidateStartMs);
    const progress = Math.min(1, heldMs / this.holdMs);

    if (progress >= 1) {
      this.rawText += letter;
      this.lockedLetter = letter;
      this.lastCommitMs = timeMs;
      this.candidate = null;
      this.candidateStartMs = null;

      return {
        committedLetter: letter,
        candidate: null,
        progress: 1,
        statusText: `Đã chốt: ${letter}`,
        rawText: this.rawText,
      };
    }

    const pct = Math.round(progress * 100);
    return {
      committedLetter: null,
      candidate: this.candidate,
      progress,
      statusText: `Đang giữ: ${this.candidate} (${pct}%)`,
      rawText: this.rawText,
    };
  }

  /**
   * Append a space character and reset the active hold candidate.
   * @returns {string}
   */
  appendSpace() {
    this.rawText += " ";
    this.candidate = null;
    this.candidateStartMs = null;
    return this.rawText;
  }

  /**
   * Delete the last character from rawText and reset the active hold candidate.
   * @returns {string}
   */
  backspace() {
    if (this.rawText.length > 0) {
      this.rawText = this.rawText.slice(0, -1);
    }
    this.candidate = null;
    this.candidateStartMs = null;
    return this.rawText;
  }

  /**
   * Clear accumulated text and reset all state machine timers.
   * @returns {string}
   */
  clear() {
    this.rawText = "";
    this.candidate = null;
    this.candidateStartMs = null;
    this.lockedLetter = null;
    this.lastCommitMs = null;
    this.noHandSinceMs = null;
    return this.rawText;
  }

  /**
   * Replace accumulated text (e.g. manual user edits in textarea) without
   * breaking active camera hold tracking.
   * @param {string} text
   * @returns {string}
   */
  setText(text) {
    this.rawText = typeof text === "string" ? text : "";
    return this.rawText;
  }

  /**
   * Return the current accumulated raw text.
   * @returns {string}
   */
  getText() {
    return this.rawText;
  }
}
