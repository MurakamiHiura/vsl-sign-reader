/**
 * Hold-to-Commit word builder state machine for VSL fingerspelling.
 *
 * Big picture:
 *   A webcam produces ~30 frames per second. If we appended every predicted
 *   letter immediately, holding "A" for 1 second would type "AAAAAAAAAAAAAAAAAAAA"!
 *   Instead, `WordBuilder` enforces a smooth "Hold-to-Commit" interaction:
 *     1. You hold a confident sign steadily for `holdMs` (default 800 ms).
 *     2. A progress bar fills from 0% to 100%, then the letter is committed ONCE
 *        and "locked" so keeping your hand up doesn't duplicate it.
 *     3. To type the next letter: either switch to a different sign, drop your
 *        hand out of frame for `rearmNoHandMs` (400 ms), or wait `sameLetterCooldownMs`
 *        (1200 ms) if you intentionally want a double letter (e.g. "OO").
 *
 *   This file is a pure JavaScript ES module with zero HTML/DOM dependencies,
 *   which makes it easy to unit-test with deterministic timestamps.
 */
export class WordBuilder {
  /**
   * Create a new Hold-to-Commit state machine.
   *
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

    // Fall back to safe defaults if any option is NaN or invalid.
    this.holdMs = Number.isFinite(parsedHold) && parsedHold > 0 ? parsedHold : 800;
    this.rearmNoHandMs =
      Number.isFinite(parsedRearm) && parsedRearm >= 0 ? parsedRearm : 400;
    this.sameLetterCooldownMs =
      Number.isFinite(parsedCooldown) && parsedCooldown >= 0
        ? parsedCooldown
        : 1200;

    // Internal state machine memory:
    this.rawText = "";             // Accumulated fingerspelled text so far
    this.candidate = null;         // Letter currently being held (not yet committed)
    this.candidateStartMs = null;  // Timestamp when the user started holding `candidate`
    this.lockedLetter = null;      // Just-committed letter blocked from instant repeat
    this.lastCommitMs = null;      // Timestamp of the most recent commit
    this.noHandSinceMs = null;     // Timestamp when the hand left the camera frame
  }

  /**
   * Change how long (in ms) the user must hold a sign before it commits.
   * Called whenever the user drags the "Thời gian giữ chữ" slider.
   *
   * @param {number} holdMs
   */
  setHoldMs(holdMs) {
    const parsed = Number(holdMs);
    if (Number.isFinite(parsed) && parsed > 0) {
      this.holdMs = parsed;
    }
  }

  /**
   * Feed one new prediction frame into the state machine and compute UI status.
   *
   * Decision flow on every animation frame:
   *   1. No hand visible -> cancel active hold; if absent >= 400ms, unlock `lockedLetter`.
   *   2. Hand visible but uncertain -> cancel active hold and show "Không chắc chắn".
   *   3. Same as `lockedLetter` -> wait until cooldown (1200ms) passes before allowing repeat.
   *   4. Different from current `candidate` -> restart the hold timer from 0%.
   *   5. Same as current `candidate` -> compute progress = heldMs / holdMs; commit at 100%!
   *
   * @param {object} input
   * @param {string | null} input.letter Predicted letter (or null when uncertain).
   * @param {boolean} input.uncertain True if confidence < threshold.
   * @param {boolean} input.handDetected True if a hand is visible in frame.
   * @param {number} input.nowMs Current timestamp in milliseconds.
   * @returns {{ committedLetter: string | null, candidate: string | null, progress: number, statusText: string, rawText: string }}
   */
  update({ letter = null, uncertain = false, handDetected = false, nowMs = Date.now() } = {}) {
    const timeMs = Number.isFinite(Number(nowMs)) ? Number(nowMs) : Date.now();

    // Case 1: No hand in frame -> clear candidate and track absence to unlock repeat lock.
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

    // A hand is visible, so reset the absence timer.
    this.noHandSinceMs = null;

    // Case 2: Model is not confident enough -> reset hold timer so noisy frames don't commit.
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

    // Case 3: Prevent accidental duplicates right after committing a letter.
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
          statusText: "Đã chốt, đổi chữ hoặc hạ tay",
          rawText: this.rawText,
        };
      }

      // Cooldown elapsed: unlock to allow deliberate repeated letters (e.g. "OO").
      this.lockedLetter = null;
    }

    // Case 4: User switched to a new letter -> start a fresh hold timer from 0%.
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

    // Case 5: User is still holding the same letter -> check if holdMs is reached.
    const heldMs =
      this.candidateStartMs === null ? 0 : Math.max(0, timeMs - this.candidateStartMs);
    const progress = Math.min(1, heldMs / this.holdMs);

    if (progress >= 1) {
      // Commit the letter to rawText and lock it against accidental repeat.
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
   * Append a space character between words and reset the active hold candidate.
   * Called by the "Dấu cách" button or the Spacebar keyboard shortcut.
   * @returns {string} Updated rawText.
   */
  appendSpace() {
    this.rawText += " ";
    this.candidate = null;
    this.candidateStartMs = null;
    return this.rawText;
  }

  /**
   * Delete the last character from rawText and reset the active hold candidate.
   * Called by the "Xóa ký tự" button or the Backspace keyboard shortcut.
   * @returns {string} Updated rawText.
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
   * Erase all accumulated text and reset every state machine timer back to idle.
   * Called by the "Xóa hết" button.
   * @returns {string} Empty string.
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
   * Sync accumulated text when the user manually types or edits in the textarea,
   * without disturbing the active webcam hold timers.
   * @param {string} text
   * @returns {string}
   */
  setText(text) {
    this.rawText = typeof text === "string" ? text : "";
    return this.rawText;
  }

  /**
   * Return the current accumulated raw text string.
   * @returns {string}
   */
  getText() {
    return this.rawText;
  }
}
