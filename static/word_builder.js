/**
 * Máy trạng thái "Giữ để chốt chữ" (Hold-to-Commit) cho đánh vần thủ ngữ VSL.
 *
 * Tổng quan:
 *   Webcam chạy ~30 khung hình/giây. Nếu hễ thấy chữ "A" là ghi ngay thì giữ tay
 *   1 giây sẽ thành "AAAAAAAAAAAAAAAAAAAA"!
 *   `WordBuilder` giải quyết vấn đề đó bằng cơ chế giữ ổn định:
 *     1. Người dùng giữ yên một ký hiệu đủ tin cậy trong `holdMs` (mặc định 800 ms).
 *     2. Thanh tiến trình chạy từ 0% lên 100%, sau đó chữ được chốt ĐÚNG 1 LẦN và
 *        bị "khóa tạm" (`lockedLetter`) để không bị lặp lại liên tục.
 *     3. Muốn gõ chữ tiếp theo: đổi sang ký hiệu khác, hạ tay khỏi khung hình ít nhất
 *        `rearmNoHandMs` (400 ms), hoặc chờ hết `sameLetterCooldownMs` (1200 ms) nếu
 *        cố tình muốn gõ 2 chữ giống nhau liền kề (ví dụ "OO").
 *
 *   Đây là ES module thuần JavaScript, không phụ thuộc HTML/DOM nên rất dễ viết
 *   unit test kiểm tra chính xác theo mốc thời gian.
 */
export class WordBuilder {
  /**
   * Khởi tạo máy trạng thái Hold-to-Commit mới.
   *
   * @param {object} [options]
   * @param {number} [options.holdMs=800] Thời gian (ms) phải giữ yên 1 chữ trước khi chốt.
   * @param {number} [options.rearmNoHandMs=400] Thời gian hạ tay liên tục (ms) để mở khóa chữ vừa chốt.
   * @param {number} [options.sameLetterCooldownMs=1200] Thời gian chờ (ms) để cho phép gõ lặp lại cùng 1 chữ.
   */
  constructor({
    holdMs = 800,
    rearmNoHandMs = 400,
    sameLetterCooldownMs = 1200,
  } = {}) {
    const parsedHold = Number(holdMs);
    const parsedRearm = Number(rearmNoHandMs);
    const parsedCooldown = Number(sameLetterCooldownMs);

    // Dùng giá trị mặc định an toàn nếu tham số truyền vào không hợp lệ.
    this.holdMs = Number.isFinite(parsedHold) && parsedHold > 0 ? parsedHold : 800;
    this.rearmNoHandMs =
      Number.isFinite(parsedRearm) && parsedRearm >= 0 ? parsedRearm : 400;
    this.sameLetterCooldownMs =
      Number.isFinite(parsedCooldown) && parsedCooldown >= 0
        ? parsedCooldown
        : 1200;

    // Bộ nhớ nội bộ của máy trạng thái:
    this.rawText = "";             // Chuỗi chữ cái đã chốt tính đến hiện tại
    this.candidate = null;         // Chữ cái đang được giữ (chưa đủ thời gian chốt)
    this.candidateStartMs = null;  // Mốc thời gian bắt đầu giữ chữ `candidate`
    this.lockedLetter = null;      // Chữ vừa chốt xong, đang bị khóa tránh lặp
    this.lastCommitMs = null;      // Mốc thời gian của lần chốt gần nhất
    this.noHandSinceMs = null;     // Mốc thời gian bàn tay bắt đầu biến mất khỏi camera
  }

  /**
   * Cập nhật thời gian giữ chữ (ms) khi người dùng kéo thanh trượt "Thời gian giữ chữ".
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
   * Nạp kết quả dự đoán của 1 khung hình mới vào máy trạng thái và tính trạng thái hiển thị.
   *
   * Luồng quyết định trên mỗi khung hình:
   *   1. Không thấy bàn tay -> hủy đếm giữ; nếu vắng mặt >= 400 ms thì mở khóa `lockedLetter`.
   *   2. Thấy tay nhưng không chắc chắn -> hủy đếm giữ và báo "Không chắc chắn".
   *   3. Trùng với chữ vừa chốt (`lockedLetter`) -> chờ đủ cooldown (1200 ms) mới cho phép lặp.
   *   4. Khác với chữ đang giữ (`candidate`) -> bắt đầu đếm lại từ 0% cho chữ mới.
   *   5. Giống chữ đang giữ -> tính `progress = heldMs / holdMs`; đạt 100% thì chốt vào `rawText`!
   *
   * @param {object} input
   * @param {string | null} input.letter Chữ cái dự đoán (hoặc null khi không chắc chắn).
   * @param {boolean} input.uncertain True nếu độ tin cậy nhỏ hơn ngưỡng.
   * @param {boolean} input.handDetected True nếu phát hiện thấy bàn tay trong khung hình.
   * @param {number} input.nowMs Mốc thời gian hiện tại (ms).
   * @returns {{ committedLetter: string | null, candidate: string | null, progress: number, statusText: string, rawText: string }}
   */
  update({ letter = null, uncertain = false, handDetected = false, nowMs = Date.now() } = {}) {
    const timeMs = Number.isFinite(Number(nowMs)) ? Number(nowMs) : Date.now();

    // Trường hợp 1: Không thấy bàn tay -> hủy chữ đang giữ và đếm thời gian vắng mặt để mở khóa.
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

    // Đã thấy bàn tay nên đặt lại bộ đếm vắng mặt.
    this.noHandSinceMs = null;

    // Trường hợp 2: Độ tin cậy thấp -> hủy đếm giữ để nhiễu không làm chốt chữ sai.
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

    // Trường hợp 3: Chặn lặp chữ ngay sau khi vừa chốt thành công.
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

      // Đã hết thời gian chờ cooldown: mở khóa để cho phép cố tình lặp chữ (vd "OO").
      this.lockedLetter = null;
    }

    // Trường hợp 4: Người dùng chuyển sang ký hiệu khác -> bắt đầu đếm mới từ 0%.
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

    // Trường hợp 5: Đang giữ ổn định cùng một chữ -> kiểm tra xem đã đủ `holdMs` chưa.
    const heldMs =
      this.candidateStartMs === null ? 0 : Math.max(0, timeMs - this.candidateStartMs);
    const progress = Math.min(1, heldMs / this.holdMs);

    if (progress >= 1) {
      // Đủ 100%: ghép chữ vào văn bản thô và khóa tạm để tránh lặp.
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
   * Thêm một dấu cách để tách từ và đặt lại chữ đang giữ.
   * Gọi khi bấm nút "Dấu cách" hoặc nhấn phím Space.
   * @returns {string} Chuỗi `rawText` sau khi cập nhật.
   */
  appendSpace() {
    this.rawText += " ";
    this.candidate = null;
    this.candidateStartMs = null;
    return this.rawText;
  }

  /**
   * Xóa ký tự cuối cùng trong `rawText` và đặt lại chữ đang giữ.
   * Gọi khi bấm nút "Xóa ký tự" hoặc nhấn phím Backspace.
   * @returns {string} Chuỗi `rawText` sau khi cập nhật.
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
   * Xóa sạch toàn bộ văn bản đã ghép và đưa mọi bộ đếm về trạng thái ban đầu.
   * Gọi khi bấm nút "Xóa hết".
   * @returns {string} Chuỗi rỗng.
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
   * Đồng bộ lại `rawText` khi người dùng tự gõ hoặc sửa trực tiếp trong ô văn bản,
   * mà không làm gián đoạn quá trình theo dõi camera.
   * @param {string} text
   * @returns {string}
   */
  setText(text) {
    this.rawText = typeof text === "string" ? text : "";
    return this.rawText;
  }

  /**
   * Trả về chuỗi văn bản thô hiện tại.
   * @returns {string}
   */
  getText() {
    return this.rawText;
  }
}
