import SwiftUI
import CoreBluetooth

struct DeviceRow: View {
    let device: CBPeripheral
    @ObservedObject var bleManager: BLEManager

    private var isConnected: Bool {
        bleManager.connectedDevice?.identifier == device.identifier
    }

    private var deviceName: String {
        device.name ?? "Omi Device"
    }

    var body: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 4) {
                Text(deviceName)
                    .font(.headline)
                Text(device.identifier.uuidString)
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }

            Spacer()

            if isConnected {
                HStack(spacing: 4) {
                    Circle()
                        .fill(Color.green)
                        .frame(width: 8, height: 8)
                    Text("Connected")
                        .font(.caption)
                        .foregroundColor(.green)
                }
            } else {
                Button(action: {
                    bleManager.connect(to: device)
                }) {
                    Text("Connect")
                        .font(.caption)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.blue)
                        .foregroundColor(.white)
                        .cornerRadius(8)
                }
            }
        }
        .padding(.vertical, 8)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(deviceName), \(isConnected ? "Connected" : "Not connected")")
    }
}

// MARK: - Preview Support

class MockPeripheral: CBPeripheral {
    private let mockName: String?
    private let mockIdentifier: UUID

    init(name: String?, identifier: UUID) {
        self.mockName = name
        self.mockIdentifier = identifier
        super.init()
    }

    override var name: String? {
        return mockName
    }

    override var identifier: UUID {
        return mockIdentifier
    }
}

#Preview("Connected Device") {
    let manager = BLEManager()
    let device = MockPeripheral(
        name: "Omi Friend",
        identifier: UUID()
    )
    manager.connectedDevice = device

    return DeviceRow(device: device, bleManager: manager)
        .padding()
}

#Preview("Disconnected Device") {
    let manager = BLEManager()
    let device = MockPeripheral(
        name: "Omi Friend",
        identifier: UUID()
    )

    return DeviceRow(device: device, bleManager: manager)
        .padding()
}

#Preview("Unnamed Device") {
    let manager = BLEManager()
    let device = MockPeripheral(
        name: nil,
        identifier: UUID()
    )

    return DeviceRow(device: device, bleManager: manager)
        .padding()
}
