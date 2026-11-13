#ifndef _WSEM_DATABASE_MODEL_SOURCE_H
#define _WSEM_DATABASE_MODEL_SOURCE_H

#include <cctype>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace WaveSem3D {

/**
 * @brief One `materials.domain[].fileorstr` entry: a tomography file, or an
 *        inline constant model written out as a property string.
 *
 * Both forms are consumed as the same tomography-format text, so nothing
 * downstream needs a special case. A property string
 *
 *     "tag_mat tag_att p1 p2 ..."
 *
 * is expanded into a 2x2x2 grid whose eight corners all carry the same values:
 *
 *     0 1 0 1 0 1        <- a synthetic unit box (see below)
 *     2 2 2
 *     tag_mat tag_att
 *     x y z p1 p2 ...    <- eight identical corners
 *
 * trilinear_interp() then reproduces that constant exactly at every point,
 * inside the box or outside it: with all eight corners equal to v, each
 * interpolation step collapses (c00 = v(1-tx) + v*tx = v), so the result is v
 * whatever the interpolation weights are. That is why the box may be synthetic
 * -- its only requirement is a non-zero extent in each direction, so the
 * dx/dy/dz divisions stay finite. The per-point coordinates are likewise
 * irrelevant (read_model_tomo reads and discards them); they are written as the
 * real corners of the box only so the text reads sensibly if it is ever dumped.
 *
 * The property list follows the tomography file's per-point layout, minus the
 * leading x y z:
 *
 *     tag_mat 0 (acoustic) : rho vp            [+ Qk      if tag_att] [+ alpha0 beta]
 *     tag_mat 1 (isotropic): rho vp vs         [+ Qk Qm   if tag_att]
 *     tag_mat 2 (aniso)    : rho c11..c66 (21) [+ Qk Qm   if tag_att]
 *
 * The trailing pair of an acoustic model is optional, so every existing fluid
 * model reads exactly as before: alpha0 (1/length, the power-law attenuation at
 * f_ref, Westervelt.pdf (7); read only when materials.attenuation.fluid.model is
 * power_law) and beta (the dimensionless nonlinearity 1 + B/2A, 0 = linear).
 *
 * A heat model (tag_mat 3) is the same shape and is built the same way, but it
 * belongs to the domain entry's `heat` key rather than `fileorstr`; Role says
 * which of the two a source is being built for, so neither can be given where
 * the other is expected.
 */
struct ModelSource {
    bool inlined = false;
    bool radial = false; //!< a 1-D radial profile (interpolated in r, not xyz)
    std::string path;   //!< file path, when !inlined
    std::string text;   //!< expanded tomography-format content, when inlined
    std::string spec;   //!< the raw config string, for error/log messages

    /**
     * @brief How a `fileorstr` entry should be read.
     *
     * Selected by the config's `type` key, which is required, so the form is
     * stated rather than guessed. AUTO is still available for entries that
     * would rather be inferred: it falls back to looks_like_property_string().
     * GRAVITY marks a gravity-only (vacuum) region: those elements have no
     * material model at all, so no file or property string is read or needed.
     */
    enum class Kind { AUTO, TOMO, STRING, GRAVITY, RADIAL };

    /**
     * @brief Which key a source is being built for.
     *
     * The two carry disjoint material tags -- `fileorstr` takes 0/1/2 and
     * `heat` takes 3 -- so the role decides which tags are legal. Without it a
     * heat model handed to `fileorstr` would flip the global attenuation and
     * anisotropy flags from what is actually its conductivity-anisotropy flag.
     */
    enum class Role { MECHANICAL, HEAT };

    /**
     * @brief parse the optional `type` hint; throws on an unrecognised value
     *
     * Several spellings are accepted for each form so the key is hard to get
     * wrong: a tomography file is "tomo"/"tomography"/"file"/"path", an inline
     * constant model is "str"/"string"/"const"/"constant"/"property"/"props",
     * and "auto" asks for the shape-based inference.
     */
    static Kind parse_kind(const std::string &s)
    {
        std::string k;
        for (char c : s) k += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (k == "auto") return Kind::AUTO;
        if (k == "tomo" || k == "tomography" || k == "file" || k == "path")
            return Kind::TOMO;
        if (k == "str" || k == "string" || k == "const" || k == "constant" ||
            k == "property" || k == "props")
            return Kind::STRING;
        if (k == "gravity" || k == "gr" || k == "vacuum")
            return Kind::GRAVITY;
        if (k == "1d" || k == "radial" || k == "profile" || k == "r")
            return Kind::RADIAL;

        throw std::runtime_error(
            "ModelSource error: unknown type '" + s + "'. Expected \"tomo\" "
            "(a tomography file), \"str\" (an inline property string), "
            "\"gravity\" (a vacuum gravity region, no model), or \"auto\" "
            "(decide from the entry itself).");
    }

    /**
     * @brief number of properties a (tag_mat, flag) pair must carry, -1 if unknown tag
     *
     * `flag` is the header's second field: attenuation for tag_mat 0/1/2, and
     * conductivity anisotropy for the heat tag 3.
     */
    static int expected_nprops(int tag_mat, int flag)
    {
        switch (tag_mat) {
            case 0: return 2  + (flag ? 1 : 0);   // rho vp        [Qk]
            case 1: return 3  + (flag ? 2 : 0);   // rho vp vs     [Qk Qm]
            case 2: return 22 + (flag ? 2 : 0);   // rho c11..c66  [Qk Qm]
            case 3: return 3  + (flag ? 2 : 0);   // rhocv k alpha  |  rhocv kx ky kz alpha
            default: return -1;
        }
    }

    /// the optional "alpha0 beta" columns of an acoustic (tag_mat 0) model
    static constexpr int FLUID_EXTRA_NPROPS = 2;

    /**
     * @brief is n a legal number of properties for (tag_mat, flag)?
     *
     * expected_nprops(), or for the acoustic tag also that plus the optional
     * alpha0/beta pair. Sets `extra` to whether the pair is present.
     */
    static bool accepts_nprops(int tag_mat, int flag, int n, bool &extra)
    {
        const int base = expected_nprops(tag_mat, flag);
        extra = (tag_mat == 0 && n == base + FLUID_EXTRA_NPROPS);
        return base >= 0 && (n == base || extra);
    }

    /** @brief what the header's second field means for this tag, for messages */
    static std::string flag_name(int tag_mat)
    {
        return (tag_mat == 3) ? "aniso_k" : "tag_att";
    }

    /** @brief split on whitespace */
    static std::vector<std::string> tokenize(const std::string &s)
    {
        std::vector<std::string> out;
        std::istringstream iss(s);
        std::string tok;
        while (iss >> tok) out.push_back(tok);
        return out;
    }

    /** @brief true if tok is an integer and nothing else ("0" yes, "0.txt" no) */
    static bool is_strict_int(const std::string &tok)
    {
        if (tok.empty()) return false;
        size_t consumed = 0;
        try {
            (void)std::stoi(tok, &consumed);
        } catch (...) {
            return false;
        }
        return consumed == tok.size();
    }

    /**
     * @brief Decide whether a config entry is a property string or a path.
     *
     * A property string always begins with two integer tags and carries at
     * least one property, so "three or more tokens whose first two are strictly
     * integers" separates the two cleanly: "./tomo_files/0.txt" is a single
     * token, and a path containing spaces cannot start with two bare integers.
     */
    static bool looks_like_property_string(const std::string &s)
    {
        const auto tok = tokenize(s);
        return tok.size() >= 3 && is_strict_int(tok[0]) && is_strict_int(tok[1]);
    }

    static ModelSource from_file(const std::string &p)
    {
        ModelSource src;
        src.inlined = false;
        src.path = p;
        src.spec = p;
        return src;
    }

    /**
     * @brief expand "tag_mat flag p1 p2 ..." into tomography-format text
     *
     * @param s    the property string
     * @param role which key it came from; decides which material tags are legal
     */
    static ModelSource from_property_string(const std::string &s,
                                            Role role = Role::MECHANICAL)
    {
        const bool heat = (role == Role::HEAT);
        const auto tok = tokenize(s);
        if (tok.size() < 3 || !is_strict_int(tok[0]) || !is_strict_int(tok[1])) {
            throw std::runtime_error(
                "ModelSource error: '" + s + "' is not a property string; expected \"" +
                (heat ? std::string("3 aniso_k rhocv k ... alpha")
                      : std::string("tag_mat tag_att p1 p2 ...")) +
                "\" with integer tags.");
        }

        const int tag_mat = std::stoi(tok[0]);
        const int flag = std::stoi(tok[1]);

        if (!heat && tag_mat == 3) {
            throw std::runtime_error(
                "ModelSource error: '" + s + "' is a heat model (tag 3), which cannot "
                "be a mechanical model. Heat properties belong to the domain entry's "
                "'heat' key.");
        }
        if (heat && tag_mat != 3) {
            throw std::runtime_error(
                "ModelSource error: '" + s + "' has material tag " +
                std::to_string(tag_mat) + ", but a heat model must be tag 3 "
                "(\"3 0 rhocv k alpha\", or \"3 1 rhocv kx ky kz alpha\").");
        }
        const int nprops = expected_nprops(tag_mat, flag);
        if (nprops < 0) {
            throw std::runtime_error(
                "ModelSource error: '" + s + "' has unknown material tag " +
                std::to_string(tag_mat) + " (expected 0 acoustic, 1 isotropic, 2 anisotropic).");
        }
        if (flag != 0 && flag != 1) {
            throw std::runtime_error(
                "ModelSource error: '" + s + "' has " + flag_name(tag_mat) + " = " +
                std::to_string(flag) + "; expected 0 or 1.");
        }

        const int ngiven = static_cast<int>(tok.size()) - 2;
        bool extra = false;
        if (!accepts_nprops(tag_mat, flag, ngiven, extra)) {
            throw std::runtime_error(
                "ModelSource error: '" + s + "' carries " + std::to_string(ngiven) +
                " properties but tag_mat=" + std::to_string(tag_mat) + " " +
                flag_name(tag_mat) + "=" + std::to_string(flag) + " needs " +
                std::to_string(nprops) + " (" + layout_hint(tag_mat, flag) + ").");
        }

        // every property must be a number
        for (size_t i = 2; i < tok.size(); i++) {
            try {
                size_t consumed = 0;
                (void)std::stod(tok[i], &consumed);
                if (consumed != tok[i].size()) throw std::invalid_argument("");
            } catch (...) {
                throw std::runtime_error(
                    "ModelSource error: '" + s + "' has non-numeric property '" +
                    tok[i] + "'.");
            }
        }

        std::ostringstream oss;
        oss << "0 1 0 1 0 1\n"      // synthetic unit box; see the class comment
            << "2 2 2\n"
            << tag_mat << " " << flag << "\n";
        // corners in the (iz,iy,ix) order read_model_tomo walks, ix fastest
        for (int iz = 0; iz < 2; iz++) {
            for (int iy = 0; iy < 2; iy++) {
                for (int ix = 0; ix < 2; ix++) {
                    oss << ix << " " << iy << " " << iz;
                    for (size_t i = 2; i < tok.size(); i++) oss << " " << tok[i];
                    oss << "\n";
                }
            }
        }

        ModelSource src;
        src.inlined = true;
        src.text = oss.str();
        src.spec = s;
        return src;
    }

    /**
     * @brief build from a config entry
     *
     * With Kind::TOMO or Kind::STRING the entry is read as asked, so a path
     * that happens to look like a property string (or the reverse) is still
     * handled correctly; Kind::AUTO tells the two apart by shape instead.
     */
    static ModelSource from_config(const std::string &s, const std::string &data_dir,
                                   Kind kind = Kind::AUTO,
                                   Role role = Role::MECHANICAL)
    {
        switch (kind) {
            case Kind::TOMO:   return from_file(data_dir + "/" + s);
            case Kind::STRING: return from_property_string(s, role);
            case Kind::GRAVITY:
                throw std::runtime_error(
                    "ModelSource error: a gravity (vacuum) region has no model; "
                    "remove the 'fileorstr' entry or drop type \"gravity\".");
            case Kind::RADIAL: {
                ModelSource m = from_file(data_dir + "/" + s);
                m.radial = true;
                return m;
            }
            case Kind::AUTO:
            default:
                if (looks_like_property_string(s)) return from_property_string(s, role);
                return from_file(data_dir + "/" + s);
        }
    }

    /** @brief human-readable name for logs and errors */
    std::string label() const
    {
        return inlined ? ("constant model [" + spec + "]") : path;
    }

    /**
     * @brief a fresh stream over the model content
     *
     * Callers read the header and the body in two separate passes, so this hands
     * back a new stream each time rather than a shared one.
     */
    std::unique_ptr<std::istream> open() const
    {
        if (inlined) {
            return std::make_unique<std::istringstream>(text);
        }
        auto fp = std::make_unique<std::ifstream>(path);
        if (!fp->is_open()) return nullptr;
        return fp;
    }

    /** @brief the property order a tag pair expects, for error messages */
    static std::string layout_hint(int tag_mat, int flag)
    {
        if (tag_mat == 3) return flag ? "rhocv kx ky kz alpha" : "rhocv k alpha";

        std::string base;
        switch (tag_mat) {
            case 0: base = "rho vp"; break;
            case 1: base = "rho vp vs"; break;
            case 2: base = "rho c11..c66(21)"; break;
            default: return "unknown tag";
        }
        if (flag) base += (tag_mat == 0) ? " Qk" : " Qk Qmu";
        if (tag_mat == 0) base += " [alpha0 beta]";
        return base;
    }
};

} // namespace WaveSem3D

#endif
