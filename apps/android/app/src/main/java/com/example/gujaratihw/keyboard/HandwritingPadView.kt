package com.example.gujaratihw.keyboard

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.os.SystemClock
import android.view.MotionEvent
import android.view.View
import android.view.accessibility.AccessibilityEvent
import com.example.gujaratihw.R
import com.example.gujaratihw.core.InkPoint
import com.example.gujaratihw.core.Stroke

/**
 * Large drawing surface. Collects raw points (view px, uptime ms) per stroke and renders them.
 * The pad itself holds no recognition logic: [listener] decides what to do on stroke start/end.
 */
class HandwritingPadView(context: Context) : View(context) {

    interface Listener {
        /** Called on pen-down before the new stroke is added (auto-commit hook). */
        fun onStrokeStart(pad: HandwritingPadView, uptimeMs: Long) {}

        /** Called on pen-up with all strokes currently on the pad. */
        fun onStrokesChanged(pad: HandwritingPadView, strokes: List<Stroke>) {}
    }

    var listener: Listener? = null
    var theme: KeyboardTheme = KeyboardTheme.from(context)
        set(value) { field = value; applyTheme(); invalidate() }
    var hint: String = context.getString(R.string.pad_hint)
        set(value) { field = value; invalidate() }

    private val finished = ArrayList<Stroke>()
    private var current: ArrayList<InkPoint>? = null

    private val inkPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = context.dp(5.5f)
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val guidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = context.dp(1f)
        pathEffect = DashPathEffect(floatArrayOf(context.dp(6f), context.dp(6f)), 0f)
    }
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        textSize = context.dp(18f)
    }
    private val rect = RectF()
    private val path = Path()

    init {
        applyTheme()
        contentDescription = context.getString(R.string.cd_pad)
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_YES
    }

    private fun applyTheme() {
        inkPaint.color = theme.ink
        dotPaint.color = theme.ink
        bgPaint.color = theme.pad
        guidePaint.color = theme.padGuide
        hintPaint.color = theme.padHint
    }

    val strokes: List<Stroke> get() = finished.toList()
    val strokeCount: Int get() = finished.size

    fun clear() {
        finished.clear()
        current = null
        invalidate()
    }

    /** Removes the last stroke; returns false if the pad was already empty. */
    fun undoStroke(): Boolean {
        if (finished.isEmpty()) return false
        finished.removeAt(finished.lastIndex)
        invalidate()
        listener?.onStrokesChanged(this, strokes)
        return true
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                listener?.onStrokeStart(this, SystemClock.uptimeMillis())
                current = arrayListOf(InkPoint(event.x, event.y, event.eventTime))
                invalidate()
            }
            MotionEvent.ACTION_MOVE -> {
                val cur = current ?: return true
                for (h in 0 until event.historySize) {
                    cur.add(InkPoint(event.getHistoricalX(h), event.getHistoricalY(h), event.getHistoricalEventTime(h)))
                }
                cur.add(InkPoint(event.x, event.y, event.eventTime))
                invalidate()
            }
            MotionEvent.ACTION_UP -> {
                val cur = current ?: return true
                val last = cur.last()
                if (last.x != event.x || last.y != event.y) cur.add(InkPoint(event.x, event.y, event.eventTime))
                finished.add(Stroke(cur.toList()))
                current = null
                invalidate()
                listener?.onStrokesChanged(this, strokes)
                sendAccessibilityEvent(AccessibilityEvent.TYPE_VIEW_CLICKED)
            }
            MotionEvent.ACTION_CANCEL -> {
                current = null
                invalidate()
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        val r = context.dp(10f)
        rect.set(0f, 0f, width.toFloat(), height.toFloat())
        canvas.drawRoundRect(rect, r, r, bgPaint)
        // Center guide lines like the iOS pad.
        canvas.drawLine(width / 2f, height * 0.12f, width / 2f, height * 0.88f, guidePaint)
        canvas.drawLine(width * 0.12f, height / 2f, width * 0.88f, height / 2f, guidePaint)

        if (finished.isEmpty() && current == null && hint.isNotEmpty()) {
            canvas.drawText(hint, width / 2f, height - context.dp(14f), hintPaint)
        }
        for (s in finished) drawStroke(canvas, s.points)
        current?.let { drawStroke(canvas, it) }
    }

    private fun drawStroke(canvas: Canvas, pts: List<InkPoint>) {
        if (pts.isEmpty()) return
        if (pts.size == 1) {
            canvas.drawCircle(pts[0].x, pts[0].y, inkPaint.strokeWidth / 2f, dotPaint)
            return
        }
        // Quadratic smoothing through midpoints (display only; the model gets raw points).
        path.reset()
        path.moveTo(pts[0].x, pts[0].y)
        for (i in 1 until pts.size) {
            val p0 = pts[i - 1]
            val p1 = pts[i]
            path.quadTo(p0.x, p0.y, (p0.x + p1.x) / 2f, (p0.y + p1.y) / 2f)
        }
        path.lineTo(pts.last().x, pts.last().y)
        canvas.drawPath(path, inkPaint)
    }
}
