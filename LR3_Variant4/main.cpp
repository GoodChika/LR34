#include <GL/freeglut.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

struct Vertex { double x, y, z; };
using Triangle = std::array<unsigned, 3>;
struct DepthMap { int height, width; std::vector<double> depth; };
struct Mesh { std::vector<Vertex> vertices; std::vector<Triangle> triangles; };

// Сетка поверхности и параметры её отображения.
Mesh mesh;
Vertex center;
double extent = 1, yaw = 0, pitch = 0, zoom = 1;
int lastX = 0, lastY = 0, winW = 1100, winH = 800;
bool dragging = false, wireframe = false;
GLuint meshList = 0;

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

// В заголовке DAT сначала записана высота, затем ширина карты.
DepthMap readDepthMap(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open input: " + path);
    auto size = in.tellg(); in.seekg(0);
    double h = readDouble(in), w = readDouble(in);
    if (!std::isfinite(h) || !std::isfinite(w) || h < 2 || w < 2 ||
        h > 100000 || w > 100000 || std::floor(h) != h || std::floor(w) != w)
        throw std::runtime_error("Invalid dimensions");
    std::uint64_t count = std::uint64_t(h) * std::uint64_t(w);
    if (count > 100000000 || std::uint64_t(size) != 16 + count * 8)
        throw std::runtime_error("DAT size does not match dimensions");
    DepthMap map{int(h), int(w), std::vector<double>(count)};
    for (double& z : map.depth) z = readDouble(in);
    return map;
}

// Построение сетки по ненулевым отсчётам карты глубины.
Mesh buildMesh(const DepthMap& map) {
    Mesh result;
    std::vector<int> indices(map.depth.size(), -1);
    for (int r = 0; r < map.height; ++r)
        for (int c = 0; c < map.width; ++c) {
            auto k = std::size_t(r) * map.width + c;
            double z = map.depth[k];
            if (z != 0 && std::isfinite(z)) {
                indices[k] = int(result.vertices.size());
                result.vertices.push_back({double(c), double(map.height - 1 - r), z});
            }
        }
    auto add = [&](int a, int b, int c) {
        if (a >= 0 && b >= 0 && c >= 0)
            result.triangles.push_back({unsigned(a), unsigned(b), unsigned(c)});
    };
    for (int r = 0; r < map.height - 1; ++r)
        for (int c = 0; c < map.width - 1; ++c) {
            int k = r * map.width + c;
            int a = indices[k], b = indices[k + 1];
            int d = indices[k + map.width], e = indices[k + map.width + 1];
            // Обход против часовой стрелки при взгляде со стороны положительной оси Z.
            add(a, d, b); add(b, d, e);
        }
    if (result.triangles.empty()) throw std::runtime_error("No surface triangles");
    return result;
}

// Координаты и индексы граней записываются в AMF без преобразований вида.
void writeAMF(const Mesh& m, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write AMF: " + path);
    out.imbue(std::locale::classic()); out << std::setprecision(17);
    out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<amf unit=\"millimeter\" version=\"1.1\">\n"
        << " <metadata type=\"description\">Depth map surface; "
        << "one coordinate unit is conventionally one millimeter; "
        << "open shell, not a closed printable solid</metadata>\n"
        << " <object id=\"0\"><mesh><vertices>\n";
    for (auto v : m.vertices)
        out << "  <vertex><coordinates><x>" << v.x << "</x><y>" << v.y
            << "</y><z>" << v.z << "</z></coordinates></vertex>\n";
    out << " </vertices><volume>\n";
    for (auto t : m.triangles)
        out << "  <triangle><v1>" << t[0] << "</v1><v2>" << t[1]
            << "</v2><v3>" << t[2] << "</v3></triangle>\n";
    out << " </volume></mesh></object>\n</amf>\n";
    if (!out) throw std::runtime_error("AMF write failed");
}

// Центр и масштаб вида определяются по границам сетки.
void fitView() {
    auto low = mesh.vertices.front(), high = low;
    for (auto v : mesh.vertices) {
        low.x = std::min(low.x,v.x); low.y = std::min(low.y,v.y);
        low.z = std::min(low.z,v.z); high.x = std::max(high.x,v.x);
        high.y = std::max(high.y,v.y); high.z = std::max(high.z,v.z);
    }
    center = {(low.x+high.x)/2,(low.y+high.y)/2,(low.z+high.z)/2};
    extent = std::max({high.x-low.x,high.y-low.y,high.z-low.z,1.0});
    yaw = pitch = 0; zoom = 1;
}

// Для каждой грани нормаль вычисляется векторным произведением её рёбер.
void compileMesh() {
    meshList = glGenLists(1); glNewList(meshList, GL_COMPILE);
    glBegin(GL_TRIANGLES);
    for (auto t : mesh.triangles) {
        auto a=mesh.vertices[t[0]], b=mesh.vertices[t[1]], c=mesh.vertices[t[2]];
        Vertex u{b.x-a.x,b.y-a.y,b.z-a.z}, v{c.x-a.x,c.y-a.y,c.z-a.z};
        glNormal3d(u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x);
        for (auto i : t) {
            auto p=mesh.vertices[i]; glVertex3d(p.x,p.y,p.z);
        }
    }
    glEnd(); glEndList();
}

// Ортографическая проекция и отрисовка поверхности или каркаса.
void display() {
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    double aspect=double(winW)/winH, half=extent*0.72/zoom;
    glOrtho(-half*aspect,half*aspect,-half,half,-extent*8,extent*8);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    GLfloat light[]={-0.4f,0.7f,1.0f,0.0f}; glLightfv(GL_LIGHT0,GL_POSITION,light);
    glRotated(pitch,1,0,0); glRotated(yaw,0,1,0);
    glTranslated(-center.x,-center.y,-center.z);
    glPolygonMode(GL_FRONT_AND_BACK,wireframe?GL_LINE:GL_FILL);
    glColor3f(0.30f,0.65f,0.85f); glCallList(meshList);
    glutSwapBuffers();
}
void reshape(int w,int h) { winW=std::max(w,1);winH=std::max(h,1);glViewport(0,0,winW,winH); }
void mouse(int button,int state,int x,int y) {
    if (button==GLUT_LEFT_BUTTON) {dragging=state==GLUT_DOWN;lastX=x;lastY=y;}
}
void motion(int x,int y) {
    if (dragging) {yaw+=(x-lastX)*0.5;pitch+=(y-lastY)*0.5;lastX=x;lastY=y;glutPostRedisplay();}
}
void wheel(int,int direction,int,int) {
    zoom=std::clamp(zoom*(direction>0?1.1:1/1.1),0.1,10.0);glutPostRedisplay();
}

// Переключение каркаса, сброс вида и выход.
void keyboard(unsigned char key,int,int) {
    if (key==27) glutLeaveMainLoop();
    if (key=='w'||key=='W') wireframe=!wireframe;
    if (key=='r'||key=='R') fitView();
    glutPostRedisplay();
}
void initializeRendering() {
    glClearColor(0.96f,0.97f,0.98f,1);glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING);glEnable(GL_LIGHT0);glEnable(GL_NORMALIZE);
    glEnable(GL_COLOR_MATERIAL);glLightModeli(GL_LIGHT_MODEL_TWO_SIDE,GL_TRUE);
    GLfloat ambient[]={0.28f,0.28f,0.28f,1};
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT,ambient);compileMesh();
}

int main(int argc,char** argv) {
    try {
        if (argc < 3 || argc > 4 || (argc == 4 && std::string(argv[3]) != "--export-only")) {
            std::cerr << "Usage: DepthMap input.dat output.amf [--export-only]\n";
            return 1;
        }
        auto map = readDepthMap(argv[1]);
        mesh = buildMesh(map);
        writeAMF(mesh, argv[2]);
        std::cout << "Width: " << map.width << " Height: " << map.height
                  << "\nVertices: " << mesh.vertices.size() << " Triangles: " << mesh.triangles.size()
                  << "\nAMF: " << argv[2] << '\n';
        if (argc == 4) return 0;

        fitView();
        int glutArgc = 1;
        char* glutArgv[] = {argv[0], nullptr};
        glutInit(&glutArgc, glutArgv);
        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
        glutInitWindowSize(winW, winH);
        glutCreateWindow("LR3 | Variant 4 | Depth map -> AMF");
        initializeRendering();
        glutDisplayFunc(display);
        glutReshapeFunc(reshape);
        glutMouseFunc(mouse);
        glutMotionFunc(motion);
        glutMouseWheelFunc(wheel);
        glutKeyboardFunc(keyboard);
        glutMainLoop();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
