import Foundation
import os

/// Process memory diagnostics (used for logging in debug builds and in tests).
public enum MemoryStats {
    /// `phys_footprint` – the number jetsam uses for the keyboard-extension memory limit.
    public static func footprintBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : nil
    }

    public static func footprintMB() -> Double {
        Double(footprintBytes() ?? 0) / 1_048_576
    }

    /// Remaining memory before the process hits its limit (0 on the simulator, which has no limit).
    public static func availableMB() -> Double {
        Double(os_proc_available_memory()) / 1_048_576
    }

    public static let log = Logger(subsystem: "com.example.gujaratihw", category: "perf")

    public static func logFootprint(_ tag: String) {
        let fp = footprintMB(), avail = availableMB()
        log.notice("[mem] \(tag, privacy: .public): footprint=\(fp, format: .fixed(precision: 1), privacy: .public) MB available=\(avail, format: .fixed(precision: 1), privacy: .public) MB")
    }
}
