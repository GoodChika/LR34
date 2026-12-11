#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace fs = std::filesystem;
constexpr double pi = 3.141592653589793;
constexpr int width = 1100, height = 800;

struct Point { double x, y, z; };
Point operator+(Point a, Point b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Point operator-(Point a, Point b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Point operator*(Point p, double k) { return {p.x * k, p.y * k, p.z * k}; }
double dot(Point a, Point b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Point cross(Point a, Point b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
Point unit(Point p) {
    double length = std::hypot(p.x, p.y, p.z);
    return length > 0 ? p * (1 / length) : Point{0, 0, 0};
}

// В конфигурации используются объекты, массивы, строки и числа.
struct Json {
    using Object = std::map<std::string, Json>;
    using Array = std::vector<Json>;
    std::variant<Object, Array, std::string, double> value;

    const Json& at(const std::string& key) const {
        const auto& object = std::get<Object>(value);
        auto item = object.find(key);
        if (item == object.end()) throw std::runtime_error("Missing JSON field: " + key);
        return item->second;
    }
    const std::string& string() const { return std::get<std::string>(value); }
    double number() const { return std::get<double>(value); }
};

class JsonReader {
    std::istream& in;

    bool take(char token) {
        in >> std::ws;
        if (in.peek() != token) return false;
        in.get();
        return true;
    }
    void expect(char token) {
        if (!take(token)) throw std::runtime_error(std::string("Expected JSON token: ") + token);
    }
    std::string readString() {
        expect('"');
        std::string result;
        for (int ch = in.get(); ch != '"'; ch = in.get()) {
            if (ch < 32) throw std::runtime_error("Invalid JSON string");
            if (ch == 92) {
                ch = in.get();
                // Имена файлов читаются в UTF-8, разделитель можно экранировать.
                if (ch != 92 && ch != '/' && ch != '"')
                    throw std::runtime_error("Unsupported escape in JSON string");
            }
            result += static_cast<char>(ch);
        }
        return result;
    }
    Json readValue(int depth) {
        if (depth > 16) throw std::runtime_error("JSON is nested too deeply");
        if (take('{')) {
            Json::Object object;
            if (!take('}')) {
                do {
                    auto key = readString();
                    expect(':');
                    if (!object.emplace(key, readValue(depth + 1)).second)
                        throw std::runtime_error("Duplicate JSON field: " + key);
                } while (take(','));
                expect('}');
            }
            return {object};
        }
        if (take('[')) {
            Json::Array array;
            if (!take(']')) {
                do { array.push_back(readValue(depth + 1)); } while (take(','));
                expect(']');
            }
            return {array};
        }
        if (in.peek() == '"') return {readString()};
        double number;
        int ch = in.peek();
        if ((ch != '-' && (ch < '0' || ch > '9')) || !(in >> number) ||
            !std::isfinite(number))
            throw std::runtime_error("Invalid JSON value");
        return {number};
    }

public:
    explicit JsonReader(std::istream& input) : in(input) {}
    Json read() {
        auto result = readValue(0);
        if ((in >> std::ws).peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Extra data after JSON");
        return result;
    }
};

enum class Model { Lambert, BlinnPhong, OrenNayar };
struct Settings {
    fs::path input, output, image;
    std::string format;
    Model model;
    Point light;
    double intensity, yaw, pitch;
    double ambient, diffuse, specular, shininess, roughness;
};

// Относительные пути отсчитываются от каталога конфигурации.
Settings loadConfig(const fs::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open config");
    file.imbue(std::locale::classic());
    auto root = JsonReader(file).read();
    const auto& output = root.at("output");
    const auto& reflection = root.at("reflection_model");
    const auto& light = root.at("light");
    const auto& camera = root.at("camera");
    const auto& model = reflection.at("model").string();
    Settings s{};
    if (model == "lambert") s.model = Model::Lambert;
    else if (model == "blinn_phong") s.model = Model::BlinnPhong;
    else if (model == "oren_nayar") s.model = Model::OrenNayar;
    else throw std::runtime_error("Unknown reflection model: " + model);

    auto base = fs::absolute(path).parent_path();
    s.input = (base / fs::u8path(root.at("input").at("file_name").string())).lexically_normal();
    s.output = (base / fs::u8path(output.at("file_name").string())).lexically_normal();
    s.image = (base / fs::u8path(root.at("image_file").string())).lexically_normal();
    s.format = output.at("format").string();
    if ((s.format != "amf" && s.format != "obj" && s.format != "ply") ||
        s.output.extension() != "." + s.format || s.image.extension() != ".bmp" ||
        s.input.extension() != ".dat")
        throw std::runtime_error("Check DAT, mesh and BMP file extensions");

    const auto& vector = std::get<Json::Array>(light.at("direction").value);
    if (vector.size() != 3) throw std::runtime_error("light.direction requires three numbers");
    Point direction{vector[0].number(), vector[1].number(), vector[2].number()};
    s.light = unit(direction);
    s.intensity = light.at("intensity").number();
    s.yaw = camera.at("yaw").number();
    s.pitch = camera.at("pitch").number();
    s.ambient = reflection.at("ambient").number();
    s.diffuse = reflection.at("diffuse").number();
    s.specular = reflection.at("specular").number();
    s.shininess = reflection.at("shininess").number();
    s.roughness = reflection.at("roughness").number();
    if (camera.at("projection").string() != "orthographic" ||
        std::abs(s.yaw) > 180 || std::abs(s.pitch) > 89 || dot(s.light, s.light) < 0.5 ||
        s.intensity < 0 || s.intensity > 10 || s.ambient < 0 || s.ambient > 1 ||
        s.diffuse < 0 || s.diffuse > 1 || s.specular < 0 || s.specular > 1 ||
        s.shininess < 1 || s.roughness < 0 || s.roughness > pi / 2)
        throw std::runtime_error("Invalid camera, light or material parameters");
    return s;
}

struct DepthMap { int height, width; std::vector<double> values; };
using Triangle = std::array<unsigned, 3>;
struct Mesh { std::vector<Point> vertices, normals; std::vector<Triangle> triangles; };

// Чтение 64-битного числа с младшим байтом в начале.
double readDouble(std::istream& in) {
    unsigned char bytes[8];
    if (!in.read(reinterpret_cast<char*>(bytes), 8))
        throw std::runtime_error("Unexpected end of DAT file");
    std::uint64_t bits = 0;
    for (int i = 0; i < 8; ++i) bits |= std::uint64_t(bytes[i]) << (8 * i);
    double value;
    static_assert(sizeof(value) == 8 && std::numeric_limits<double>::is_iec559);
    std::memcpy(&value, &bits, 8);
    return value;
}

DepthMap readDepthMap(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open DAT file");
    auto size = in.tellg();
    in.seekg(0);
    double h = readDouble(in), w = readDouble(in);
    if (!std::isfinite(h) || !std::isfinite(w) || h < 2 || w < 2 ||
        h > 100000 || w > 100000 || std::floor(h) != h || std::floor(w) != w)
        throw std::runtime_error("Invalid DAT dimensions");
    auto count = std::uint64_t(h) * std::uint64_t(w);
    if (count > 10000000 || std::uint64_t(size) != 16 + count * 8)
        throw std::runtime_error("DAT size does not match dimensions");
    DepthMap map{int(h), int(w), std::vector<double>(count)};
    for (double& z : map.values) z = readDouble(in);
    return map;
}

// Триангуляция сетки и усреднение нормалей смежных граней по площади.
Mesh buildMesh(const DepthMap& map) {
    Mesh mesh;
    std::vector<int> index(map.values.size(), -1);
    for (int r = 0; r < map.height; ++r) {
        for (int c = 0; c < map.width; ++c) {
            auto k = std::size_t(r) * map.width + c;
            double z = map.values[k];
            if (std::isfinite(z) && z != 0) {
                index[k] = int(mesh.vertices.size());
                mesh.vertices.push_back({double(c), double(map.height - 1 - r), z});
            }
        }
    }
    auto add = [&](int a, int b, int c) {
        if (a >= 0 && b >= 0 && c >= 0)
            mesh.triangles.push_back({unsigned(a), unsigned(b), unsigned(c)});
    };
    for (int r = 0; r + 1 < map.height; ++r) {
        for (int c = 0; c + 1 < map.width; ++c) {
            auto k = std::size_t(r) * map.width + c;
            int a = index[k], b = index[k + 1];
            int d = index[k + map.width], e = index[k + map.width + 1];
            add(a, d, b);
            add(b, d, e);
        }
    }
    if (mesh.triangles.empty()) throw std::runtime_error("No surface triangles");
    mesh.normals.resize(mesh.vertices.size());
    for (auto [a, b, c] : mesh.triangles) {
        auto n = cross(mesh.vertices[b] - mesh.vertices[a], mesh.vertices[c] - mesh.vertices[a]);
        for (auto i : {a, b, c}) mesh.normals[i] = mesh.normals[i] + n;
    }
    for (auto& n : mesh.normals) n = unit(n);
    return mesh;
}

void writeAMF(std::ostream& out, const Mesh& mesh) {
    out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<amf unit=\"millimeter\" version=\"1.1\">\n"
        << " <object id=\"0\"><mesh><vertices>\n";
    for (auto [x, y, z] : mesh.vertices)
        out << "  <vertex><coordinates><x>" << x << "</x><y>" << y
            << "</y><z>" << z << "</z></coordinates></vertex>\n";
    out << " </vertices><volume>\n";
    for (auto [a, b, c] : mesh.triangles)
        out << "  <triangle><v1>" << a << "</v1><v2>" << b
            << "</v2><v3>" << c << "</v3></triangle>\n";
    out << " </volume></mesh></object>\n</amf>\n";
}

void writeOBJ(std::ostream& out, const Mesh& mesh) {
    for (auto [x, y, z] : mesh.vertices) out << "v " << x << ' ' << y << ' ' << z << '\n';
    for (auto [a, b, c] : mesh.triangles)
        out << "f " << a + 1 << ' ' << b + 1 << ' ' << c + 1 << '\n';
}

void writePLY(std::ostream& out, const Mesh& mesh) {
    out << "ply\nformat ascii 1.0\nelement vertex " << mesh.vertices.size()
        << "\nproperty double x\nproperty double y\nproperty double z\n"
        << "element face " << mesh.triangles.size()
        << "\nproperty list uchar int vertex_indices\nend_header\n";
    for (auto [x, y, z] : mesh.vertices) out << x << ' ' << y << ' ' << z << '\n';
    for (auto [a, b, c] : mesh.triangles) out << "3 " << a << ' ' << b << ' ' << c << '\n';
}

// Положение камеры не влияет на экспортируемые координаты.
void exportMesh(const Mesh& mesh, const Settings& s) {
    fs::create_directories(s.output.parent_path());
    std::ofstream out(s.output);
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    if (s.format == "amf") writeAMF(out, mesh);
    else if (s.format == "obj") writeOBJ(out, mesh);
    else writePLY(out, mesh);
    out.close();
    if (!out) throw std::runtime_error("Cannot write mesh");
}

using Color = std::array<unsigned char, 3>;

// Одна формула отражения вычисляется для каждого видимого пикселя.
Color shade(Point n, Point view, Point half, const Settings& s) {
    double nl = std::clamp(dot(n, s.light), 0.0, 1.0);
    double nv = std::clamp(dot(n, view), 0.0, 1.0);
    double diffuse = 0, specular = 0;
    if (nl > 0 && nv > 0) {
        diffuse = s.diffuse * nl;
        if (s.model == Model::BlinnPhong)
            specular = s.specular * std::pow(std::max(0.0, dot(n, half)), s.shininess);
        if (s.model == Model::OrenNayar) {
            double sigma2 = s.roughness * s.roughness;
            double a = 1 - 0.5 * sigma2 / (sigma2 + 0.33);
            double b = 0.45 * sigma2 / (sigma2 + 0.09);
            Point lightPlane = s.light - n * nl;
            Point viewPlane = view - n * nv;
            double azimuth = std::max(0.0, dot(unit(lightPlane), unit(viewPlane)));
            double low = std::min(nl, nv), high = std::max(nl, nv);
            double sinAlpha = std::sqrt(1 - low * low);
            double tanBeta = std::sqrt(1 - high * high) / high;
            diffuse *= a + b * azimuth * sinAlpha * tanBeta;
        }
    }
    constexpr std::array<double, 3> base{0.30, 0.63, 0.83};
    Color rgb{};
    for (int c = 0; c < 3; ++c) {
        double value = base[c] * (s.ambient + s.intensity * diffuse) + s.intensity * specular;
        rgb[c] = static_cast<unsigned char>(std::lround(255 * std::clamp(value, 0.0, 1.0)));
    }
    return rgb;
}

double edge(Point a, Point b, Point p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

// Ортографическая проекция, растеризация треугольников и буфер глубины.
std::vector<Color> render(const Mesh& mesh, const Settings& s) {
    double yaw = s.yaw * pi / 180, pitch = s.pitch * pi / 180;
    Point right{std::cos(yaw), 0, -std::sin(yaw)};
    Point view{std::sin(yaw) * std::cos(pitch), std::sin(pitch),
               std::cos(yaw) * std::cos(pitch)};
    Point up = cross(view, right);
    Point half = unit(s.light + view);
    std::vector<Point> screen;
    screen.reserve(mesh.vertices.size());
    Point origin = mesh.vertices.front();
    for (auto v : mesh.vertices) {
        Point p = v - origin;
        screen.push_back({dot(p, right), dot(p, up), dot(p, view)});
    }
    double left = screen.front().x, rightEdge = left;
    double bottom = screen.front().y, top = bottom;
    for (auto p : screen) {
        left = std::min(left, p.x); rightEdge = std::max(rightEdge, p.x);
        bottom = std::min(bottom, p.y); top = std::max(top, p.y);
    }
    double scale = 0.87 * std::min(width / std::max(1.0, rightEdge - left),
                                   height / std::max(1.0, top - bottom));
    for (auto& p : screen) {
        p.x = width / 2.0 + (p.x - (left + rightEdge) / 2) * scale;
        p.y = height / 2.0 - (p.y - (bottom + top) / 2) * scale;
    }
    std::vector<Color> image(width * height, Color{245, 247, 250});
    std::vector<double> depth(image.size(), -std::numeric_limits<double>::infinity());
    for (auto [i, j, k] : mesh.triangles) {
        Point a = screen[i], b = screen[j], c = screen[k];
        double area = edge(a, b, c);
        if (std::abs(area) < 1e-10) continue;
        int x0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x}))));
        int x1 = std::min(width - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
        int y0 = std::max(0, int(std::floor(std::min({a.y, b.y, c.y}))));
        int y1 = std::min(height - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                Point p{x + 0.5, y + 0.5, 0};
                double u = edge(b, c, p) / area;
                double v = edge(c, a, p) / area;
                double w = 1 - u - v;
                if (std::min({u, v, w}) < -1e-10) continue;
                double z = u * a.z + v * b.z + w * c.z;
                auto pixel = std::size_t(y) * width + x;
                if (z <= depth[pixel]) continue;
                depth[pixel] = z;
                Point normal = mesh.normals[i] * u + mesh.normals[j] * v + mesh.normals[k] * w;
                image[pixel] = shade(unit(normal), view, half, s);
            }
        }
    }
    return image;
}

// BMP хранит строки снизу вверх, а компоненты цвета в порядке BGR.
void saveBMP(const fs::path& path, const std::vector<Color>& image) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    constexpr int rowSize = (width * 3 + 3) / 4 * 4;
    constexpr int dataSize = rowSize * height;
    auto write = [&](std::uint32_t value, int bytes) {
        for (int i = 0; i < bytes; ++i) out.put(static_cast<char>((value >> (8 * i)) & 255));
    };
    out << "BM";
    write(54 + dataSize, 4); write(0, 4); write(54, 4);
    write(40, 4); write(width, 4); write(height, 4); write(1, 2); write(24, 2);
    write(0, 4); write(dataSize, 4); write(0, 4); write(0, 4); write(0, 4); write(0, 4);
    std::array<unsigned char, rowSize> row{};
    for (int y = height - 1; y >= 0; --y) {
        for (int x = 0; x < width; ++x) {
            auto rgb = image[std::size_t(y) * width + x];
            row[3 * x] = rgb[2]; row[3 * x + 1] = rgb[1]; row[3 * x + 2] = rgb[0];
        }
        out.write(reinterpret_cast<const char*>(row.data()), row.size());
    }
    out.close();
    if (!out) throw std::runtime_error("Cannot write BMP");
}

int main(int argc, char* argv[]) {
    try {
        if (argc > 3 || (argc == 3 && std::string(argv[2]) != "--export-only"))
            throw std::runtime_error("Usage: DepthMap [config.json] [--export-only]");
        auto settings = loadConfig(fs::u8path(argc > 1 ? argv[1] : "config.json"));
        auto map = readDepthMap(settings.input);
        auto mesh = buildMesh(map);
        exportMesh(mesh, settings);
        if (argc < 3) saveBMP(settings.image, render(mesh, settings));
        std::cout << map.width << " x " << map.height << '\n'
                  << "Vertices: " << mesh.vertices.size() << '\n'
                  << "Triangles: " << mesh.triangles.size() << '\n'
                  << "Export: " << settings.output.filename().u8string() << '\n';
        if (argc < 3) std::cout << "Image: " << settings.image.filename().u8string() << '\n';
    } catch (const std::bad_variant_access&) {
        std::cerr << "Error: invalid JSON field type\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
